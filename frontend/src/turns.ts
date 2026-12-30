import type { Evidence, StoredMessage, Video } from './api'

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
  if (video.status === 'READY') return '视频已解析完成。'
  if (video.status === 'FAILED') return '视频解析失败，请检查视频来源后重新提交。'
  if (video.status === 'CANCELLED') return '视频解析已取消。'
  if (video.status === 'RETRYING') return '解析暂时中断，正在等待重试。'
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
  const lead = ready ? '视频已解析完成。' : ''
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
  const status = videos.find(v => v.task_id === m.task_ids?.[0])?.status ?? m.upload_status
  if (status === 'READY') return '视频已解析完成。'
  if (status === 'FAILED') return '视频解析失败，请检查视频来源后重新提交。'
  if (status === 'CANCELLED') return '视频解析已取消。'
  return '视频正在解析，请稍后。'
}

export type EvidenceChip = { label: string; time: string; detail: string }

const evidenceKinds: Record<string, string> = {
  SUBTITLE: '字幕',
  ASR: '语音',
  OCR: '画面文字',
  FRAME: '画面',
  FRAME_DESCRIPTION: '画面描述',
  VIDEO_METADATA: '信息',
}

function clock(ms: number) {
  const seconds = Math.max(0, Math.floor(ms / 1000))
  const hours = Math.floor(seconds / 3600)
  const minutes = Math.floor(seconds / 60) % 60
  const rest = seconds % 60
  return (hours ? [hours, minutes, rest] : [minutes, rest])
    .map((n) => String(n).padStart(2, '0'))
    .join(':')
}

// 把回答证据转成可读的引用条：类型 + 起点时间，悬停显示视频与时间段。
export function evidenceChips(evidence: Evidence[] | undefined, videos: Video[] = []): EvidenceChip[] {
  if (!evidence?.length) return []
  return evidence.map((e) => {
    const kind = evidenceKinds[e.type] || '资料'
    const start = Number.isFinite(e.start_ms) ? e.start_ms : 0
    const end = Number.isFinite(e.end_ms) ? e.end_ms : start
    const index = videos.findIndex((v) => v.id === e.video_id)
    const name = index >= 0 ? '视频 ' + (index + 1) : '视频'
    const time = clock(start)
    return {
      label: kind,
      time,
      detail: `${name} · ${kind} ${time}${end > start ? '–' + clock(end) : ''}`,
    }
  })
}

export type ChatRow = StoredMessage & { attachment?: { kind: 'LOCAL' | 'ONLINE'; name: string } }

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
