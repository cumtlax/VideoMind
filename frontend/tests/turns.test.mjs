import test from 'node:test'
import assert from 'node:assert/strict'
import { conversationRows } from '../src/turns.ts'

const q = {
  id: 'q',
  turn_id: 't',
  role: 'USER',
  content: '解析这段视频',
  status: 'WAITING_FOR_VIDEO',
  steps: [{ stage: 'tool_end', tool: 'create_output', action: 'summary', status: 'waiting' }],
  task_ids: ['real'],
  files: [],
}
const video = {
  task_id: 'real',
  status: 'PARTIAL',
  current_stage: 'TRANSCRIBING',
  completed_parts: 2,
  total_parts: 4,
}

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
