import type { DemoNode, DemoTrace } from './types'

export type CellState = 'normal' | 'in' | 'excluded' | 'mid' | 'compare' | 'found' | 'used' | 'path' | 'active'

export interface ArrayCell {
  index: number
  value: number
  state: CellState
  label: string
}

export interface PointerMark {
  label: 'L' | 'R' | 'mid'
  index: number
}

export interface VariableRow {
  name: string
  before: string
  after: string
  changed: boolean
  initial: boolean
}

export interface TreeLayoutNode {
  id: string
  parent_id: string | null
  depth: number
  choice: number | null
  x: number
  y: number
  onPath: boolean
  active: boolean
  complete: boolean
}

export interface TreeLayout {
  nodes: TreeLayoutNode[]
  links: { from: TreeLayoutNode; to: TreeLayoutNode }[]
  width: number
  height: number
  maxDepth: number
}

const VARIABLE_ORDER = ['i', 'left', 'right', 'mid', 'target', 'path', 'used']

export function clampStep(trace: DemoTrace, index: number): number {
  const last = Math.max(0, trace.frames.length - 1)
  if (!Number.isFinite(index)) return 0
  return Math.min(last, Math.max(0, Math.trunc(index)))
}

export function stepLabel(index: number): string {
  return index === 0 ? '初始状态' : '第 ' + index + ' 步'
}

export function formatValue(value: unknown): string {
  if (value === undefined || value === null) return '—'
  if (Array.isArray(value)) {
    return '[' + value.map((item) => (typeof item === 'boolean' ? (item ? 'true' : 'false') : String(item))).join(', ') + ']'
  }
  if (typeof value === 'boolean') return value ? 'true' : 'false'
  return String(value)
}

export function variableRows(trace: DemoTrace, index: number): VariableRow[] {
  const frame = trace.frames[index]
  if (!frame) return []
  const previous = index > 0 ? trace.frames[index - 1] : null
  const keys = Object.keys(frame.variables)
  const names = [...VARIABLE_ORDER.filter((name) => keys.includes(name)), ...keys.filter((name) => !VARIABLE_ORDER.includes(name))]
  return names.map((name) => {
    const after = frame.variables[name]
    const before = previous ? previous.variables[name] : undefined
    return {
      name,
      before: previous ? formatValue(before) : '初值',
      after: formatValue(after),
      changed: previous ? formatValue(before) !== formatValue(after) : false,
      initial: !previous,
    }
  })
}

export function arrayCells(trace: DemoTrace, index: number): ArrayCell[] {
  const frame = trace.frames[index]
  if (!frame) return []
  const input = trace.spec.input as { nums?: number[] }
  const nums = Array.isArray(input.nums) ? input.nums : []
  const operands = (frame.operands || {}) as Record<string, unknown>
  if (trace.algorithm === 'binary_search') {
    const left = Number(frame.variables.left)
    const right = Number(frame.variables.right)
    const mid = frame.variables.mid as number | null
    const closed = trace.variant === 'closed'
    return nums.map((value, i) => {
      const inside = closed ? i >= left && i <= right : i >= left && i < right
      let state: CellState = inside ? 'in' : 'excluded'
      if (inside && mid === i) {
        if (frame.event === 'found') state = 'found'
        else if (frame.event === 'compare') state = operands.relation === 'eq' ? 'compare' : 'mid'
        else state = 'mid'
      }
      return { index: i, value, state, label: String(i) }
    })
  }
  const used = Array.isArray(frame.variables.used) ? (frame.variables.used as boolean[]) : []
  const path = Array.isArray(frame.variables.path) ? (frame.variables.path as number[]) : []
  const activeIndex = typeof operands.index === 'number' ? operands.index : -1
  const pathDepth = new Map<number, number>()
  path.forEach((value, order) => {
    const at = nums.indexOf(value)
    if (at >= 0) pathDepth.set(at, order + 1)
  })
  return nums.map((value, i) => {
    let state: CellState = used[i] ? 'used' : 'normal'
    if (pathDepth.has(i)) state = 'path'
    if (activeIndex === i) state = 'active'
    const order = pathDepth.get(i)
    return {
      index: i,
      value,
      state,
      label: order ? '第 ' + order + ' 位' : String(i),
    }
  })
}

export function pointerMarks(trace: DemoTrace, index: number): PointerMark[] {
  if (trace.algorithm !== 'binary_search') return []
  const frame = trace.frames[index]
  if (!frame) return []
  const marks: PointerMark[] = []
  for (const label of ['L', 'mid', 'R'] as const) {
    const key = label === 'L' ? 'left' : label === 'mid' ? 'mid' : 'right'
    const value = frame.variables[key]
    if (typeof value === 'number') marks.push({ label, index: value })
  }
  return marks
}

export function visibleNodes(trace: DemoNode[], index: number): DemoNode[] {
  return trace.filter((node) => node.created_frame <= index)
}

export function activePath(nodes: DemoNode[], activeNode: string | null): Set<string> {
  const byId = new Map(nodes.map((node) => [node.id, node]))
  const path = new Set<string>()
  let cursor = activeNode
  while (cursor) {
    path.add(cursor)
    cursor = byId.get(cursor)?.parent_id ?? null
  }
  return path
}

export function layoutTree(trace: DemoTrace, index: number): TreeLayout {
  const visible = visibleNodes(trace.nodes, index)
  const active = trace.frames[index]?.active_node ?? null
  const path = activePath(visible, active)
  const byParent = new Map<string, DemoNode[]>()
  const known = new Set(visible.map((node) => node.id))
  for (const node of visible) {
    const key = node.parent_id && known.has(node.parent_id) ? node.parent_id : ''
    const list = byParent.get(key) || []
    list.push(node)
    byParent.set(key, list)
  }
  const placed = new Map<string, TreeLayoutNode>()
  const gapX = 46
  const gapY = 58
  let nextLeaf = 0
  let maxDepth = 0
  const place = (node: DemoNode): TreeLayoutNode => {
    maxDepth = Math.max(maxDepth, node.depth)
    const children = byParent.get(node.id) || []
    let x: number
    if (!children.length) {
      x = nextLeaf * gapX
      nextLeaf += 1
    } else {
      const xs = children.map((child) => place(child).x)
      x = (Math.min(...xs) + Math.max(...xs)) / 2
    }
    const layout: TreeLayoutNode = {
      id: node.id,
      parent_id: node.parent_id,
      depth: node.depth,
      choice: node.choice,
      x,
      y: node.depth * gapY,
      onPath: path.has(node.id),
      active: node.id === active,
      complete: !path.has(node.id) && children.length > 0,
    }
    placed.set(node.id, layout)
    return layout
  }
  const roots = visible.filter((node) => !node.parent_id)
  roots.forEach((root) => place(root))
  const nodes = visible.map((node) => placed.get(node.id)).filter(Boolean) as TreeLayoutNode[]
  const links: TreeLayout['links'] = []
  for (const node of nodes) {
    if (node.parent_id && placed.has(node.parent_id)) links.push({ from: placed.get(node.parent_id)!, to: node })
  }
  return {
    nodes,
    links,
    width: Math.max(gapX, nextLeaf * gapX),
    height: Math.max(gapY, (maxDepth + 1) * gapY),
    maxDepth,
  }
}

const VARIANT_LABELS: Record<string, string> = {
  'binary_search.closed': '704 二分查找 · 闭区间',
  'binary_search.half_open': '704 二分查找 · 左闭右开',
  'permutations.used_array': '46 全排列 · used 数组',
}

export function variantLabel(trace: DemoTrace): string {
  return VARIANT_LABELS[trace.algorithm + '.' + trace.variant] || trace.algorithm + ' · ' + trace.variant
}

export function rangeCaption(trace: DemoTrace, index: number): string {
  const frame = trace.frames[index]
  if (!frame) return ''
  if (trace.algorithm === 'binary_search') {
    const { left, right, target } = frame.variables as { left: number; right: number; target: number }
    return trace.variant === 'closed'
      ? `闭区间 [${left}, ${right}]，目标 ${target}`
      : `左闭右开 [${left}, ${right})，目标 ${target}`
  }
  return 'nums（数组）与 used 标记'
}

export type ParsedInput =
  | { ok: true; input: { nums: number[]; target?: number } }
  | { ok: false; error: string }

const INT_TEXT = /^-?(?:0|[1-9]\d*)$/
const MAX_SAFE = Number.MAX_SAFE_INTEGER

type IntegerList = { ok: true; list: number[] } | { ok: false; error: string }

function parseIntegers(text: string, label: string, max: number): IntegerList {
  const trimmed = text.trim()
  if (!trimmed) return { ok: false, error: `${label}不能为空` }
  const parts = trimmed.split(/[\s,，、]+/).filter(Boolean)
  if (!parts.length) return { ok: false, error: `${label}不能为空` }
  if (parts.length > max) return { ok: false, error: `${label}最多 ${max} 个整数` }
  const list: number[] = []
  for (const part of parts) {
    if (!INT_TEXT.test(part)) return { ok: false, error: `${label}只能包含整数，不能有小数、字母或布尔值` }
    const value = Number(part)
    if (!Number.isSafeInteger(value) || Math.abs(value) > MAX_SAFE) {
      return { ok: false, error: `${label}中的 ${part} 超出安全整数范围` }
    }
    list.push(value)
  }
  return { ok: true, list }
}

/** 前端先校验输入文本再转数值；后端仍会独立复验。 */
export function parseDemoInput(trace: DemoTrace, numsText: string, targetText: string): ParsedInput {
  const nums = parseIntegers(numsText, 'nums', trace.algorithm === 'binary_search' ? 64 : 5)
  if (!nums.ok) return nums
  if (trace.algorithm === 'binary_search') {
    if (nums.list.some((value, i) => i > 0 && nums.list[i - 1] > value)) {
      return { ok: false, error: '二分查找要求 nums 为非降序整数数组' }
    }
    const target = parseIntegers(targetText, 'target', 1)
    if (!target.ok) return target
    return { ok: true, input: { nums: nums.list, target: target.list[0] } }
  }
  if (nums.list.length < 1) return { ok: false, error: '全排列至少需要 1 个整数' }
  if (new Set(nums.list).size !== nums.list.length) return { ok: false, error: '全排列暂不支持重复值' }
  return { ok: true, input: { nums: nums.list } }
}

export function inputText(trace: DemoTrace): { nums: string; target: string } {
  const input = trace.spec.input as { nums?: number[]; target?: number }
  return {
    nums: (input.nums || []).join(', '),
    target: typeof input.target === 'number' ? String(input.target) : '',
  }
}
