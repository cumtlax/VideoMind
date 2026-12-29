import type { StoredMessage, Video } from './api'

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
  if (targets.length === 1 && ids.length === 1) return progressText(targets[0]) + '资料就绪后我会自动回答。'
  if (targets.length > 1) return targets.map((v) => '《' + v.title + '》' + progressText(v)).join('\n')
  return '正在等待视频资料，准备好后我会自动回答。'
}

// 待答任务暂存在问题行。视图始终把进度放到助手一侧，真实回复到达后替换占位。
export function conversationRows(messages: StoredMessage[], videos: Video[]): StoredMessage[] {
  const answers = new Map(
    messages.filter((m) => m.role === 'ASSISTANT' && m.turn_id).map((m) => [m.turn_id, m]),
  )
  const questions = new Set(messages.filter((m) => m.role === 'USER').map((m) => m.turn_id))
  return messages.flatMap((m): StoredMessage[] => {
    if (!m.turn_id) return [m]
    if (m.role === 'ASSISTANT') return questions.has(m.turn_id) ? [] : [m]
    const question = { ...m, steps: [], tools: [] }
    const reply = answers.get(m.turn_id)
    if (reply) return [question, reply]
    if (!['WAITING_FOR_VIDEO', 'READY_TO_RUN', 'RUNNING', 'FAILED'].includes(m.status)) return [question]
    return [
      question,
      { ...m, id: 'pending-' + m.id, role: 'ASSISTANT', content: pendingText(m, videos), files: [] },
    ]
  })
}
