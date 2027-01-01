import { isSchemaV2 } from './visualization/types'
import type { Visualization } from './visualization'
import type { LearningArtifact, LearningNote, VisualizationCommand, VisualizationDetail } from './visualization/types'

export type Evidence = { video_id: string; start_ms: number; end_ms: number; type: string }
export type Tool = { tool: string; action?: string | null }
export type Step = { item?:number; sampled_ms?:number[]; frames_left?:number; reason?:string; call_id?:string; at_ms?:number; duration_ms?:number; status?:string; count?:number; stage: string; tool?: string; action?: string | null; batch?: number; total?: number }
export type Video = {
  id: string
  task_id: string
  title: string
  current_stage: string | null
  source_type: 'LOCAL' | 'ONLINE'
  current: boolean
  status: string
  duration_ms: number | null
  completed_parts: number
  total_parts: number
  parse_ms?: number | null
  bili_page?: number | null
  source?: string | null
  error_message?: string | null
}
export type User = { id: string; username: string }
export type VideoSubmission = { video_id: string; task_id: string; status: string }
export type Token = { access_token: string; token_type: string; expires_in: number }
export type Conversation = { id: string; title: string | null; created_at: string; updated_at: string }
export type StoredMessage = {
  upload?: 'LOCAL' | 'ONLINE' | null
  video_id?: string | null
  upload_status?: string | null
  visualizations?: Visualization[]
  learning_artifacts?: LearningArtifact[]
  trace_id?: string | null
  usage?: Usage | null
  id: string
  turn_id: string | null
  evidence: Evidence[]
  tools: Tool[]
  steps: Step[]
  task_ids?: string[]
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
  duration_ms: number
}
export type AskTarget = { video_id?: string; submitted_task_id?: string }
export type AskContext = { visualization_id: string; revision: number; step: number }
export type AskResponse = {
  visualizations?: Visualization[]
  learning_artifacts?: LearningArtifact[]
  visualization_command?: VisualizationCommand | null
  turn_id: string
  answer: string
  status: string
  wait_status: string | null
  evidence: Evidence[]
  usage: Usage
}
const API_BASE = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/, '')

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string, traceId?: string | null) {
    super(traceId && status >= 500 ? `${message}（追踪编号 ${traceId}）` : message)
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
  if (response.status === 204) return undefined as T
  const body = await response.json().catch(() => ({}))
  if (!response.ok) {
    if (response.status === 422 && path.startsWith('/api/auth/'))
      throw new ApiError(422, '请检查用户名格式，密码不能为空或全为空格。')
    const detail = typeof body.detail === 'string' ? body.detail : '请求失败，请稍后重试。'
    throw new ApiError(response.status, detail, response.headers.get("X-Trace-ID"))
  }
  return body as T
}

function checkedTrace(data: VisualizationDetail) {
  if (!isSchemaV2(data)) throw new Error('暂时无法播放此版本的演示。')
  return data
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
  pauseVideo(id: string, taskId?: string) {
    const query = taskId ? '?task_id=' + encodeURIComponent(taskId) : ''
    return request('/api/videos/' + id + '/pause' + query, { method: 'POST' })
  },
  resumeVideo(id: string, taskId?: string) {
    const query = taskId ? '?task_id=' + encodeURIComponent(taskId) : ''
    return request('/api/videos/' + id + '/resume' + query, { method: 'POST' })
  },
  play(cid: string, id: string) {
    return request<{ external: string | null }>('/api/media/' + cid + '/' + id + '/play', {
      method: 'POST',
    })
  },
  streamUrl(cid: string, id: string) {
    return `${API_BASE}/api/media/${cid}/${id}/stream`
  },
  add(cid: string, source: File | string, traceId: string) {
    const headers = { "X-Trace-ID": traceId }
    if (typeof source === 'string')
      return request<VideoSubmission>('/api/videos/url', {
        method: 'POST',
        headers,
        body: JSON.stringify({ conversation_id: cid, url: source }),
      })
    const form = new FormData()
    form.append('conversation_id', cid)
    form.append('file', source)
    return request<VideoSubmission>('/api/videos/upload', { method: 'POST', headers, body: form })
  },
  logout() {
    return request('/api/media/session', { method: 'DELETE' })
  },
  conversations() {
    return request<Conversation[]>('/api/conversations?limit=100')
  },
  deleteConversation(id: string) {
    return request<void>('/api/conversations/' + id, { method: 'DELETE' })
  },
  renameConversation(id: string, title: string) {
    return request<Conversation>('/api/conversations/' + id, {
      method: 'PATCH',
      body: JSON.stringify({ title }),
    })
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
  ask(conversationId: string, content: string, signal: AbortSignal, traceId: string, target: AskTarget, context?: AskContext) {
    const headers = new Headers({ Accept: 'text/event-stream', 'Content-Type': 'application/json', 'X-Trace-ID': traceId })
    const accessToken = token()
    if (accessToken) headers.set('Authorization', 'Bearer ' + accessToken)
    const body: Record<string, unknown> = { content, vision: true, request_id: traceId, ...target }
    if (context) body.visualization_context = context
    return fetch(API_BASE + '/api/conversations/' + conversationId + '/messages', {
      method: 'POST',
      headers,
      signal,
      body: JSON.stringify(body),
    })
  },
  openEvents(conversationId: string, lastEventId: string | null, signal: AbortSignal) {
    const headers = new Headers({ Accept: 'text/event-stream' })
    const accessToken = token()
    if (accessToken) headers.set('Authorization', `Bearer ${accessToken}`)
    if (lastEventId) headers.set('Last-Event-ID', lastEventId)
    return fetch(`${API_BASE}/api/conversations/${conversationId}/events?timeout=120`, { headers, signal })
  },
  visualization(id: string, revision?: number) {
    const query = revision ? `?revision=${revision}` : ''
    return request<VisualizationDetail>('/api/visualizations/' + id + query).then(checkedTrace)
  },
  createRevision(id: string, body: { base_revision: number; input: Record<string, unknown>; request_id: string }) {
    return request<VisualizationDetail>('/api/visualizations/' + id + '/revisions', {
      method: 'POST',
      body: JSON.stringify(body),
    }).then(checkedTrace)
  },
  note(id: string) {
    return request<LearningNote>('/api/notes/' + id)
  },
}

export function clearToken() {
  localStorage.removeItem('videomind.access_token')
}

export function saveToken(accessToken: string) {
  localStorage.setItem('videomind.access_token', accessToken)
}
