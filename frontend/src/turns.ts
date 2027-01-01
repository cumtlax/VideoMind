import type { AskResponse, Step, Evidence, StoredMessage, Video } from './api'

const stages: Record<string, string> = {
  PREPARING: '正在检查视频来源',
  ACQUIRING: '正在获取字幕或音轨',
  READING_SUBTITLES: '正在处理字幕',
  ANALYZING_FRAMES: '正在分析画面与文字',
  TRANSCRIBING: '正在转写语音',
  INDEXING: '正在建立检索索引',
}

export function progressText(video: Video) {
  if (video.status === 'PENDING') return '视频已提交，正在排队等待解析。'
  if (video.status === 'READY')
    return video.error_message ? '视频已处理，部分资料不完整。' + video.error_message : '视频已解析完成。'
  if (video.status === 'FAILED')
    return '视频解析失败' + (video.error_message ? '：' + video.error_message : '，请检查视频来源后重新提交。')
  if (video.status === 'CANCELLED') return '视频解析已取消。'
  if (video.status === 'RETRYING') return '解析暂时中断，正在等待重试。' + (video.error_message || '')
  if (video.status === 'PAUSED') return '视频解析已暂停。'
  const stage = stages[video.current_stage || ''] || '正在解析视频'
  return (
    stage +
    (video.total_parts ? '，已完成 ' + video.completed_parts + ' / ' + video.total_parts + ' 段。' : '。')
  )
}

function pendingText(m: StoredMessage, videos: Video[]) {
  const ids = m.task_ids || []
  const targets = videos.filter((v) => ids.includes(v.task_id))
  const ready =
    ids.length > 0 && targets.length === ids.length && targets.every((v) => v.status === 'READY')
  const lead = ready ? (targets.some(v => v.error_message) ? '视频已处理，部分资料不完整。' : '视频已解析完成。') : ''
  if (m.status === 'FAILED') {
    const failed = targets.find((v) => v.status === 'FAILED' || v.status === 'CANCELLED')
    if (failed) return progressText(failed)
    const summary = m.steps?.find((s) => s.action === 'summary' && s.status === 'failed')
    if (summary)
      return (
        lead +
        (summary.reason || '这次未能生成总结。') +
        (ready ? '请重新发送总结请求，无需重新上传视频。' : '请检查视频状态后重新提问。')
      )
    return lead + '这次未能完成自动回答，请重新提问。'
  }
  if (m.status === 'RUNNING') return lead + '正在根据视频资料回答你的问题。'
  if (m.status === 'READY_TO_RUN' || ready) return lead + '正在等待自动回答。'
  if (targets.some((v) => v.status === 'PAUSED')) return '视频解析已暂停，继续解析后我会自动回答。'
  if (targets.length === 1 && ids.length === 1) return progressText(targets[0]) + '资料就绪后我会自动回答。'
  if (targets.length > 1) return targets.map((v) => '《' + v.title + '》' + progressText(v)).join('\n')
  return '正在等待视频资料，准备好后我会自动回答。'
}

function receipt(m: StoredMessage, videos: Video[]) {
  const video = videos.find(v => v.task_id === m.task_ids?.[0])
  const status = video?.status ?? m.upload_status
  if (video && ['READY', 'FAILED', 'RETRYING', 'CANCELLED'].includes(video.status)) return progressText(video)
  if (status === 'READY') return '视频已解析完成。'
  if (status === 'FAILED') return '视频解析失败，请检查视频来源后重新提交。'
  if (status === 'CANCELLED') return '视频解析已取消。'
  return '视频正在解析，请稍后。'
}

export type ChatRow = StoredMessage & { attachment?: { kind: 'LOCAL' | 'ONLINE'; name: string } }

export type ReplyEvent = {
  turn_id: string
  message_id: string
  status: string
  answer: string | null
  steps: Step[]
  evidence: Evidence[]
  visualizations: StoredMessage['visualizations']
  learning_artifacts?: StoredMessage['learning_artifacts']
  usage: StoredMessage['usage']
}

// 续答只更新对应轮次。断线重连时的旧进度不能覆盖已完成的正文。
export function updatePending(messages: StoredMessage[], event: ReplyEvent): boolean {
  const q = messages.find(m => m.role === 'USER' && m.turn_id === event.turn_id && !m.upload)
  if (!q) return false
  if (messages.some(m => m.role === 'ASSISTANT' && m.turn_id === event.turn_id)) return false
  if (q.status === 'FAILED') return true
  q.status = event.status
  q.steps = event.steps
  if (event.answer !== null && event.status === 'COMPLETED') {
    messages.push({ ...q, id: event.message_id, role: 'ASSISTANT', content: event.answer,
      evidence: event.evidence, visualizations: event.visualizations,
      learning_artifacts: event.learning_artifacts, usage: event.usage,
      created_at: new Date().toISOString() })
  }
  return true
}

// 使用已核验的 SSE 结果立即展示，随后由服务端历史接替。
export function applyReply(
  messages: StoredMessage[], reply: AskResponse, question: string, trace: string,
  steps: Step[], taskId?: string, upload?: { kind: 'LOCAL' | 'ONLINE'; name: string },
): StoredMessage[] {
  const id = reply.turn_id
  const list = messages.filter(m => m.turn_id !== id)
  const base = { turn_id: id, created_at: new Date().toISOString(), trace_id: trace,
    status: reply.status, tools: [], steps, evidence: [], task_ids: taskId ? [taskId] : [] }
  if (upload && !list.some(m => m.upload && m.trace_id === trace))
    list.push({ ...base, id: 'upload-' + id, turn_id: null, role: 'USER', content: upload.name, upload: upload.kind })
  list.push({ ...base, id: 'q-' + id, role: 'USER', content: question })
  if (reply.status === 'COMPLETED')
    list.push({ ...base, id: 'a-' + id, role: 'ASSISTANT', content: reply.answer,
      usage: reply.usage, evidence: reply.evidence, visualizations: reply.visualizations,
      learning_artifacts: reply.learning_artifacts })
  return list
}

// 同一次发送的附件和问答共用追踪编号。仅在当前会话的显示层合并，不拿链接参与问答。
export function conversationRows(messages: StoredMessage[], videos: Video[]): ChatRow[] {
  const answers = new Map(
    messages.filter((m) => m.role === 'ASSISTANT' && m.turn_id).map((m) => [m.turn_id, m]),
  )
  const questions = new Set(messages.filter((m) => m.role === 'USER').map((m) => m.turn_id))
  const attachments = new Map<string, StoredMessage>()
  const paired = new Set<string>()
  const byTrace = new Map<string, StoredMessage>()
  for (const m of messages) {
    if (m.role !== 'USER') continue
    if (m.upload) {
      if (m.trace_id) byTrace.set(m.trace_id, m)
      continue
    }
    const trace = m.trace_id || (m.turn_id && answers.get(m.turn_id)?.trace_id)
    const upload = trace && byTrace.get(trace)
    if (upload) {
      attachments.set(m.id, upload)
      paired.add(upload.id)
      byTrace.delete(trace)
    }
  }
  return messages.flatMap((m): ChatRow[] => {
    if (m.role === 'USER' && m.upload) {
      if (paired.has(m.id)) return []
      return [
        { ...m, attachment: { kind: m.upload, name: m.content }, content: '' },
        { ...m, id: 'receipt-' + m.id, role: 'ASSISTANT', content: receipt(m, videos), upload: null },
      ]
    }
    if (!m.turn_id) return [m]
    if (m.role === 'ASSISTANT') return questions.has(m.turn_id) ? [] : [m]
    const question: ChatRow = { ...m, steps: [], tools: [] }
    const upload = attachments.get(m.id)
    if (upload?.upload) question.attachment = { kind: upload.upload, name: upload.content }
    const reply = answers.get(m.turn_id)
    if (reply) return [question, reply]
    if (!['WAITING_FOR_VIDEO', 'READY_TO_RUN', 'RUNNING', 'FAILED'].includes(m.status)) return [question]
    return [
      question,
      { ...m, id: 'pending-' + m.id, role: 'ASSISTANT', content: pendingText(m, videos) },
    ]
  })
}
