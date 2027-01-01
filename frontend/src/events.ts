import type { ReplyEvent } from './turns'
import { api, ApiError, type Step, type Video, type AskTarget, type AskContext, type AskResponse } from './api'

type VideoUpdate = Pick<
  Video,
  'status' | 'task_id' | 'total_parts' | 'completed_parts' | 'current_stage'
> & { video_id: string; error?: string | null }

// 按空行拼合事件。UTF-8 字符和换行都可能跨数据块。
async function* packets(response: Response) {
  if (!response.body) throw Error('无法读取进度，请刷新后重试。')
  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  try {
    while (true) {
      const { done, value } = await reader.read()
      if (done) buffer += decoder.decode() + "\n\n"
      else buffer += decoder.decode(value, { stream: true })
      const blocks = buffer.split(/\r?\n\r?\n/)
      buffer = blocks.pop() || ''
      for (const block of blocks) {
        const type = block.match(/^event: *(.*)$/m)?.[1]
        const data = block.match(/^data: *(.*)$/m)?.[1]
        if (type && data) yield { type, data: JSON.parse(data), id: block.match(/^id: *(.*)$/m)?.[1] }
      }
      if (done) return
    }
  } finally {
    reader.releaseLock()
  }
}

export async function ask(
  cid: string,
  content: string,
  signal: AbortSignal,
  traceId: string,
  target: AskTarget,
  step: (value: Step) => void,
  context?: AskContext,
): Promise<AskResponse> {
  const response = await api.ask(cid, content, signal, traceId, target, context)
  if (!response.ok) {
    const body = await response.json().catch(() => ({}))
    throw new ApiError(
      response.status,
      typeof body.detail === 'string' ? body.detail : '问题发送失败，请稍后再试。',
      response.headers.get('X-Trace-ID') || traceId,
    )
  }
  if (response.headers.get('content-type')?.includes('application/json')) return response.json()
  for await (const message of packets(response)) {
    if (message.type === 'agent.progress') step(message.data)
    if (message.type === 'agent.error') throw new ApiError(message.data.status, message.data.detail, message.data.trace_id || traceId)
    if (message.type === 'agent.result') return message.data
  }
  throw Error('接收回答时连接中断，请查看会话记录。')
}

export async function listen(
  cid: string,
  signal: AbortSignal,
  refresh: (video: boolean) => void,
  expire: () => void,
  update: (v: VideoUpdate) => void,
  message: (event: ReplyEvent) => boolean,
) {
  let cursor: string | null = null
  let delay = 800
  while (!signal.aborted) {
    try {
      const response = await api.openEvents(cid, cursor, signal)
      if (response.status === 401) {
        if (!signal.aborted) expire()
        return
      }
      if (response.status === 404) return
      if (!response.ok) throw Error()
      for await (const { type, data, id } of packets(response)) {
        if (signal.aborted) return
        if (id) cursor = id
        if (type === 'connected') refresh(true)
        else if (type === 'video.progress') update(data)
        else if (type.startsWith('message.') && !message(data)) refresh(false)
        delay = 800
      }
    } catch {
      delay = Math.min(10000, delay * 2)
    }
    if (!signal.aborted) await new Promise((resolve) => setTimeout(resolve, delay))
  }
}
