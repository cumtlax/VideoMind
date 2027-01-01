// 确定性演示协议 v2（服务端轨迹为唯一事实源，前端只按帧下标展示快照）。

export interface StackFrame {
  depth: number
  node: string
  i: number | null
}

export interface DemoFrame {
  index: number
  event: string
  line_id: string | null
  phase: 'after'
  variables: Record<string, unknown>
  stack: StackFrame[]
  active_node: string | null
  result_count: number
  description: string
  operands?: Record<string, unknown> | null
}

export interface DemoNode {
  id: string
  parent_id: string | null
  depth: number
  choice_index: number | null
  choice: number | null
  created_frame: number
}

export interface DemoCode {
  language: string
  ref: string
  text: string
  lines: Record<string, number>
}

export interface DemoTrace {
  schema_version: 2
  engine_version: string
  algorithm: string
  variant: string
  spec: {
    algorithm: string
    variant: string
    input: Record<string, unknown>
  }
  code_ref: string
  code: DemoCode
  frames: DemoFrame[]
  nodes: DemoNode[]
  results: unknown[]
  result: unknown
  total_steps: number
  /** 应用服务附加的版本信息（核心轨迹可缺省）。 */
  revision?: number
  latest_revision?: number
  revisions?: VisualizationSummary[]
  title?: string | null
  source_label?: string | null
  source_refs?: unknown[]
  created_at?: string | null
  request_id?: string | null
  base_revision?: number | null
}

export interface VisualizationSummary {
  revision: number
  created_at?: string | null
  source_label?: string | null
  title?: string | null
}

export interface VisualizationCommand {
  type: 'locate'
  command_id: string
  visualization_id: string
  revision: number
  step: number
  event?: string
  occurrence?: number
}

/** 详情响应：应用服务在核心轨迹上附加 ID、版本与来源。 */
export interface VisualizationDetail extends DemoTrace {
  visualization_id: string
  revision: number
  latest_revision?: number
  source_label?: string | null
  source_refs?: unknown[]
  revisions?: VisualizationSummary[]
}

/** 旧协议（历史消息）仍由旧播放器读取，此类型只描述 v2 轨迹。 */
export function isSchemaV2(value: unknown): value is DemoTrace {
  if (!value || typeof value !== 'object') return false
  const trace = value as Partial<DemoTrace>
  return trace.schema_version === 2 && Array.isArray(trace.frames) && trace.frames.length > 0
}

/** 消息中引用的学习产物（不内嵌完整轨迹）。 */
export interface LearningArtifact {
  type: 'visualization' | 'note'
  id: string
  revision: number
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
