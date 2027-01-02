// 演示协议 v2（服务端轨迹为唯一事实源，前端只按帧下标展示快照）。

export type GraphState = 'default' | 'active' | 'waiting' | 'done' | 'error'

export interface GraphNode {
  id: string
  label: string
  state?: GraphState
  note?: string
}

export interface GraphEdge {
  from: string
  to: string
  slot?: 'left' | 'right' | ''
  state?: GraphState
  label?: string
}

export interface GraphPointer {
  name: string
  node: string
}

/** 通用节点关系图：tree=左右子树，linear=线性表/链，network=一般有向图。 */
export interface DemoGraph {
  layout?: 'tree' | 'linear' | 'network'
  nodes: GraphNode[]
  edges: GraphEdge[]
  pointers?: GraphPointer[]
}

export interface StackItem {
  id: string
  call: string
  status?: string
}

export interface DemoFrame {
  index: number
  event: string
  line_id: string | null
  variables: Record<string, unknown>
  description: string
  svg?: string
  rows?: (Pick<DemoFrame, 'values' | 'pointers' | 'highlight'> & { label?: string })[]
  values?: (string | number)[]
  pointers?: Record<string, number>
  highlight?: number[]
  region?: [number, number, number]
  graph?: DemoGraph
  stack?: StackItem[]
  stack_depth?: number
  hidden_rows?: number
}

export interface DemoCode {
  start_ms?: number | null
  language: string
  ref: string
  text: string
  lines: Record<string, number>
}

export interface DemoTrace {
  visualization_id?: string
  alternatives?: DemoTrace[]
  schema_version: 2
  engine_version: string
  algorithm: string
  variant: string
  spec: {
    algorithm: string
    pending_methods?: string[]
    problems?: {
      group: string
      index: number
      items: { title: string; methods: string[]; start_ms: number }[]
      ids: Record<string, string>
    }
    name?: string
    origin?: string
    summary?: string | null
    stages?: { title: string; detail: string; lines: number[] }[]
    time?: string
    space?: string
    approach?: string
    variant: string
    input: Record<string, unknown>
    columns?: number
  }
  code: DemoCode
  frames: DemoFrame[]
  result: unknown
  total_steps: number
  example?: string | null
  title?: string | null
  source_label?: string | null
  source_refs?: unknown[]
  created_at?: string | null
}

export interface VisualizationCommand {
  method?: number
  type: 'locate'
  command_id: string
  visualization_id: string
  example?: string | null
  step: number
  event?: string
}

/** 详情响应：应用服务在核心轨迹上附加 ID 与来源。 */
export interface VisualizationDetail extends DemoTrace {
  visualization_id: string
}

/** 演示轨迹 v2 类型守卫。 */
export function isSchemaV2(value: unknown): value is DemoTrace {
  if (!value || typeof value !== 'object') return false
  const trace = value as Partial<DemoTrace>
  return trace.schema_version === 2 && ['array', 'bars', 'grid', 'graph', 'free'].includes(trace.variant ?? '') && Array.isArray(trace.frames) && trace.frames.length > 0
}

/** 消息中引用的学习产物（不内嵌完整轨迹）。 */
export interface LearningArtifact {
  type: 'visualization' | 'note'
  id: string
  title?: string | null
  source_label?: string | null
  video_id?: string | null
}

/** 学习笔记内容。 */
export interface LearningNote {
  id: string
  title?: string | null
  content: string
  references?: unknown
}
