import test from 'node:test'
import assert from 'node:assert/strict'
import { updatePending, applyReply, conversationRows } from '../src/turns.ts'

const q = {
  id: 'q',
  turn_id: 't',
  role: 'USER',
  content: '解析这段视频',
  status: 'WAITING_FOR_VIDEO',
  steps: [{ stage: 'tool_end', tool: 'create_output', action: 'summary', status: 'waiting' }],
  task_ids: ['real'],
}
const video = {
  task_id: 'real',
  status: 'PARTIAL',
  current_stage: 'TRANSCRIBING',
  completed_parts: 2,
  total_parts: 4,
}

const sent = {
  id: 'upload-1',
  turn_id: 'upload-1',
  role: 'USER',
  status: 'COMPLETED',
  content: 'https://www.bilibili.com/video/BV1xG4y1F7nC?p=1',
  upload: 'ONLINE',
  upload_status: 'PENDING',
  task_ids: ['real'],
  trace_id: 'send-1',
  steps: [], tools: [],
}

test('只发链接或文件时保留用户气泡和独立的助手回执', () => {
  const file = { ...sent, id: 'file', turn_id: 'file', trace_id: 'send-2',
    content: '我的视频.mp4', upload: 'LOCAL', task_ids: ['other'], upload_status: 'READY' }
  const rows = conversationRows([sent, file], [video])
  assert.deepEqual(rows.map(r => r.role), ['USER', 'ASSISTANT', 'USER', 'ASSISTANT'])
  assert.deepEqual(rows[0].attachment, { kind: 'ONLINE', name: sent.content })
  assert.equal(rows[1].content, '视频正在解析，请稍后。')
  assert.deepEqual(rows[2].attachment, { kind: 'LOCAL', name: '我的视频.mp4' })
  assert.equal(rows[3].content, '视频已解析完成。')
  const refreshed = conversationRows([sent], [{ ...video, status: 'READY' }])
  assert.equal(refreshed[1].content, '视频已解析完成。')
  assert.equal(refreshed[0].id, sent.id)
})

test('同次提交的附件跟随问题，待答和最终回复都不重复回执', () => {
  const pending = { ...q, trace_id: sent.trace_id }
  const [user, waiting] = conversationRows([sent, pending], [video])
  assert.equal(user.content, q.content)
  assert.equal(user.attachment.name, sent.content)
  assert.equal(waiting.id, 'pending-q')
  const reply = { id: 'reply', role: 'ASSISTANT', turn_id: 't', trace_id: sent.trace_id, content: '回答' }
  const final = conversationRows([sent, { ...q, status: 'COMPLETED' }, reply], [video])
  assert.equal(final.length, 2)
  assert.equal(final[0].attachment.name, sent.content)
  assert.equal(final[1].content, '回答')
  assert.equal(conversationRows([sent, q], [video]).length, 4)
})

test('待答记录在助手一侧，跟随原任务而非当前选中的视频', () => {
  const [user, bot] = conversationRows(
    [q],
    [{ ...video, task_id: 'other', current: true, completed_parts: 3 }, video],
  )
  assert.equal(user.content, q.content)
  assert.deepEqual(user.steps, [])
  assert.equal(bot.role, 'ASSISTANT')
  assert.match(bot.content, /转写语音.*2 \/ 4/)
  assert.equal(bot.steps.length, 1)
  assert.equal(conversationRows([q], [{ ...video, completed_parts: 3 }])[1].content.includes('3 / 4'), true)
})
test('总结失败区别于视频解析失败', () => {
  const failed = { ...q, status: 'FAILED', steps: [{ ...q.steps[0], status: 'failed' }] }
  const ready = conversationRows([failed], [{ ...video, status: 'READY' }])[1]
  assert.equal(ready.role, 'ASSISTANT')
  assert.match(ready.content, /已解析完成.*未能生成总结.*无需重新上传/)
  assert.match(conversationRows([failed], [{ ...video, status: 'FAILED' }])[1].content, /视频解析失败/)
  assert.doesNotMatch(
    conversationRows([failed], [{ ...video, task_id: 'new', status: 'READY' }])[1].content,
    /已解析完成/,
  )
})
test('自动回复替换进度且不会覆盖后续问题', () => {
  const reply = { id: 'r', turn_id: 't', role: 'ASSISTANT', content: '最终回答' }
  const other = { ...q, id: 'next', turn_id: 'next', status: 'COMPLETED' }
  const rows = conversationRows([q, other, reply], [])
  assert.deepEqual(
    rows.map((m) => m.id),
    ['q', 'r', 'next'],
  )
  assert.equal(rows[1].content, '最终回答')
})

test('自动抽帧时展示视觉处理进度', () => {
  const frames = { ...video, current_stage: 'ANALYZING_FRAMES' }
  const [, reply] = conversationRows([q], [frames])
  assert.match(reply.content, /正在分析画面与文字.*2 \/ 4/)
})

test('已核验回答无需等待历史请求，重放同轮只显示一次', () => {
  const result = { turn_id: 'id', answer: '结果', status: 'COMPLETED', evidence: [], visualizations: [] }
  const apply = ms => applyReply(ms, result, '问题', 'trace', [], 'task', { kind: 'LOCAL', name: 'a.mp4' })
  const rows = conversationRows(apply(apply([])), [])
  assert.deepEqual(rows.map(r => r.content), ['问题', '结果'])
  assert.equal(rows[0].attachment.name, 'a.mp4')
})

test('即时待答回执跟随提交的任务更新', () => {
  const ms = applyReply([], {turn_id:'id', status:'WAITING_FOR_VIDEO'}, '问题', 'trace', [], 'real')
  assert.match(conversationRows(ms, [video])[1].content, /自动回答/)
})

test('后台续答更新原问题，迟到的进度和重复事件不会覆盖正文', () => {
  const ms = [{...q}, {...q, id:'next', turn_id:'next'}]
  const event = {turn_id:'t', message_id:'answer', status:'COMPLETED', answer:'已核验', steps:[]}
  assert.equal(updatePending(ms, {...event, turn_id:'other'}), false)
  assert.equal(updatePending(ms, event), true)
  updatePending(ms, event)
  updatePending(ms, {...event, answer:null, status:'RUNNING'})
  const rows = conversationRows(ms, [video])
  assert.equal(rows[1].content, '已核验')
  assert.equal(rows[2].id, 'next')
  assert.equal(ms.length, 3)
})

test('回执展示对应任务的详细错误、恢复警告和正常完成状态', () => {
  const detail = '第 7 段 00:10:00.000–00:10:05.000 语音识别失败（HTTP 400）'
  for (const status of ['READY', 'FAILED', 'RETRYING']) {
    const rows = conversationRows([sent], [{ ...video, status, error_message: detail }])
    assert.ok(rows[1].content.includes(detail))
    if (status === 'READY') assert.match(rows[1].content, /部分资料不完整/)
  }
  const rows = conversationRows([sent], [{ ...video, task_id: 'unrelated', status: 'FAILED', error_message: detail }])
  assert.ok(!rows[1].content.includes(detail))
})
