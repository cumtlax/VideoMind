export type Evidence = { video_id: string; start_ms: number; end_ms: number; type: string }
export type Video = {
  id: string
  title: string
  source_type: 'LOCAL' | 'ONLINE'
  current: boolean
  status: string
  duration_ms: number | null
  completed_parts: number
  total_parts: number
}
export type User = { id: string; username: string }
export type Token = { access_token: string; token_type: string; expires_in: number }
export type Conversation = { id: string; title: string | null; created_at: string; updated_at: string }
export type StoredMessage = {
  id: string
  turn_id: string | null
  evidence: Evidence[]
  files: string[]
  role: 'USER' | 'ASSISTANT'
  content: string
  status: string
  created_at: string
}
export type Usage = {
  calls: number
  measured: number
  input_tokens: number
  output_tokens: number
  total_tokens: number
}
export type AskResponse = {
  turn_id: string
  answer: string
  status: string
  wait_status: string | null
  evidence: Evidence[]
  files: string[]
  usage: Usage
}
export const API_BASE = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/, '')

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

function token(): string | null {
  return localStorage.getItem('videomind.access_token')
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers)
  headers.set('Accept', 'application/json')
  if (init.body && !(init.body instanceof FormData) && !headers.has('Content-Type'))
    headers.set('Content-Type', 'application/json')
  const accessToken = token()
  if (accessToken) headers.set('Authorization', `Bearer ${accessToken}`)
  const response = await fetch(`${API_BASE}${path}`, { ...init, headers })
  if (response.ok && path.includes('/files/')) return (await response.text()) as T
  const body = await response.json().catch(() => ({}))
  if (!response.ok) {
    if (response.status === 422 && path.startsWith('/api/auth/'))
      throw new ApiError(422, '请检查用户名格式和密码长度。')
    const detail = typeof body.detail === 'string' ? body.detail : '请求失败，请稍后重试。'
    throw new ApiError(response.status, detail)
  }
  return body as T
}

export const api = {
  register(username: string, password: string) {
    return request<User>('/api/auth/register', {
      method: 'POST',
      body: JSON.stringify({ username, password }),
    })
  },
  login(username: string, password: string) {
    return request<Token>('/api/auth/login', {
      method: 'POST',
      body: JSON.stringify({ username, password }),
    })
  },
  me() {
    return request<User>('/api/auth/me')
  },
  videos(cid: string) {
    return request<Video[]>('/api/conversations/' + cid + '/videos')
  },
  select(cid: string, id: string) {
    return request('/api/media/' + cid + '/' + id + '/select', { method: 'POST' })
  },
  play(cid: string, id: string) {
    return request<{ external: string | null }>('/api/media/' + cid + '/' + id + '/play', {
      method: 'POST',
    })
  },
  file(cid: string, turn: string, name: string) {
    return request<string>('/api/media/' + cid + '/files/' + turn + '/' + encodeURIComponent(name))
  },
  add(cid: string, source: File | string) {
    if (typeof source === 'string')
      return request<{ video_id: string }>('/api/videos/url', {
        method: 'POST',
        body: JSON.stringify({ conversation_id: cid, url: source }),
      })
    const form = new FormData()
    form.append('conversation_id', cid)
    form.append('file', source)
    return request<{ video_id: string }>('/api/videos/upload', { method: 'POST', body: form })
  },
  logout() {
    return request('/api/media/session', { method: 'DELETE' })
  },
  conversations() {
    return request<Conversation[]>('/api/conversations?limit=100')
  },
  createConversation(title: string) {
    return request<Conversation>('/api/conversations', {
      method: 'POST',
      body: JSON.stringify({ title }),
    })
  },
  messages(conversationId: string, offset = 0) {
    return request<StoredMessage[]>(
      `/api/conversations/${conversationId}/messages?limit=100&offset=${offset}`,
    )
  },
  ask(conversationId: string, content: string, vision = false) {
    return request<AskResponse>(`/api/conversations/${conversationId}/messages`, {
      method: 'POST',
      body: JSON.stringify({ content, vision }),
    })
  },
  openEvents(conversationId: string, lastEventId: string | null, signal: AbortSignal) {
    const headers = new Headers({ Accept: 'text/event-stream' })
    const accessToken = token()
    if (accessToken) headers.set('Authorization', `Bearer ${accessToken}`)
    if (lastEventId) headers.set('Last-Event-ID', lastEventId)
    return fetch(`${API_BASE}/api/conversations/${conversationId}/events?timeout=120`, { headers, signal })
  },
}

export function clearToken() {
  localStorage.removeItem('videomind.access_token')
}

export function saveToken(accessToken: string) {
  localStorage.setItem('videomind.access_token', accessToken)
}
