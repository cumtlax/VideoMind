import { api } from './api'

// 事件仅通知客户端重新读取当前会话。建立连接时也拉取一次，覆盖断线窗口。
export async function listen(
  cid: string,
  signal: AbortSignal,
  refresh: (video: boolean) => void,
  expire: () => void,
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
      if (!response.ok || !response.body) throw Error()
      const reader = response.body.getReader()
      const decoder = new TextDecoder()
      let buffer = ''
      while (!signal.aborted) {
        const { done, value } = await reader.read()
        if (done) break
        buffer += decoder.decode(value, { stream: true })
        const blocks = buffer.split(/\r?\n\r?\n/)
        buffer = blocks.pop() || ''
        let video = false,
          changed = false
        for (const block of blocks) {
          const type = block.match(/^event: *(.*)$/m)?.[1]
          cursor = block.match(/^id: *(.*)$/m)?.[1] || cursor
          if (type === 'connected' || type === 'video.progress') video = true
          if (type?.startsWith('message.')) changed = true
        }
        if (!signal.aborted && (video || changed)) refresh(video)
        delay = 800
      }
    } catch {
      delay = Math.min(10000, delay * 2)
    }
    if (!signal.aborted) await new Promise((resolve) => setTimeout(resolve, delay))
  }
}
