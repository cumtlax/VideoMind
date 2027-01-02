// 通用节点关系图的确定性布局。位置只取决于节点顺序与边，不随状态改变，便于前后帧位置稳定。
import type { DemoGraph, GraphEdge, GraphNode, GraphState } from './types'

export interface PlacedNode {
  id: string
  label: string
  state: GraphState
  note: string
  x: number
  y: number
  width: number
  height: number
}

export interface PlacedEdge {
  key: string
  from: string
  to: string
  path: string
  label: string
  labelX: number
  labelY: number
  state: GraphState
  slot: string
  arrow: string
  dashed: boolean
  back: boolean
}

export interface PlacedPointer {
  name: string
  x: number
  y: number
  label: string
}

export interface GraphLayoutResult {
  layout: 'tree' | 'linear' | 'network'
  nodes: PlacedNode[]
  edges: PlacedEdge[]
  pointers: PlacedPointer[]
  width: number
  height: number
  empty: boolean
}

const PAD = 24
const GAP_X = 22
const NODE_H = 34
const FONT = 13.5
const LEVEL_GAP = 112
const STEP_GAP = 46
const MIN_W = 320
const MIN_H = 170
const ARROW = 9

const STATES: GraphState[] = ['default', 'active', 'waiting', 'done', 'error']
const stateOf = (value: unknown): GraphState =>
  STATES.includes(value as GraphState) ? (value as GraphState) : 'default'

/** 中文按全角、其余按半角估算文字宽度，并据此裁剪，避免标签溢出节点。 */
export function charWidth(ch: string, size = FONT): number {
  return /[\u2E80-\u9FFF\uF900-\uFAFF\uFF00-\uFFEF]/.test(ch) ? size : size * 0.6
}

export function textWidth(text: string, size = FONT): number {
  let total = 0
  for (const ch of text) total += charWidth(ch, size)
  return total
}

export function fitText(text: string, maxWidth: number, size = FONT): string {
  if (textWidth(text, size) <= maxWidth) return text
  let used = 0
  let out = ''
  const room = maxWidth - charWidth('…', size)
  for (const ch of text) {
    used += charWidth(ch, size)
    if (used > room) break
    out += ch
  }
  return out + '…'
}

/** 按可用宽度折行：空格与中文单字处可断行，ASCII 片段和括号内容不拆开；超过 maxLines 时末行裁剪。 */
export function wrapText(text: string, maxWidth: number, size = FONT, maxLines = 2): string[] {
  const tokens: string[] = []
  let run = ''
  let group = ''
  for (const ch of text) {
    if (group) {
      group += ch
      if (ch === ')' || ch === ']') {
        tokens.push(group)
        group = ''
      }
      continue
    }
    if (ch === '(' || ch === '[') {
      if (run) {
        tokens.push(run)
        run = ''
      }
      group = ch
      continue
    }
    if (ch === ' ') {
      if (run) {
        tokens.push(run + ch)
        run = ''
      } else if (tokens.length) tokens[tokens.length - 1] += ch
      continue
    }
    if (/[\u2E80-\u9FFF\uF900-\uFAFF\uFF00-\uFFEF]/.test(ch)) {
      if (run) {
        tokens.push(run)
        run = ''
      }
      tokens.push(ch)
      continue
    }
    run += ch
  }
  if (group) tokens.push(group)
  else if (run) tokens.push(run)
  const lines: string[] = []
  let line = ''
  for (const part of tokens) {
    const next = line + part
    if (line.trim() && textWidth(next.trimEnd(), size) > maxWidth) {
      lines.push(fitText(line.trimEnd(), maxWidth, size))
      line = part.trimStart()
    } else {
      line = next
    }
  }
  if (line.trim()) lines.push(fitText(line.trimEnd(), maxWidth, size))
  if (lines.length <= maxLines) return lines
  const rest = lines.slice(maxLines - 1).join('')
  return [...lines.slice(0, maxLines - 1), fitText(rest, maxWidth, size)]
}

const widthOf = (label: string) => Math.min(150, Math.max(44, Math.ceil(textWidth(label)) + 22))

interface Point {
  x: number
  y: number
}

interface Box extends Point {
  width: number
  height: number
}

/** 从节点中心朝 (dx, dy) 方向射出时与节点边框的交点。 */
function borderPoint(box: Box, dx: number, dy: number): Point {
  const length = Math.hypot(dx, dy) || 1
  const ux = dx / length
  const uy = dy / length
  const tx = box.width / 2 / (Math.abs(ux) || 1e-9)
  const ty = box.height / 2 / (Math.abs(uy) || 1e-9)
  const t = Math.min(tx, ty)
  return { x: box.x + ux * t, y: box.y + uy * t }
}

function arrowPoints(tip: Point, ux: number, uy: number): string {
  const bx = tip.x - ux * ARROW
  const by = tip.y - uy * ARROW
  const px = -uy * 4.4
  const py = ux * 4.4
  return `${tip.x.toFixed(1)},${tip.y.toFixed(1)} ${(bx + px).toFixed(1)},${(by + py).toFixed(1)} ${(bx - px).toFixed(1)},${(by - py).toFixed(1)}`
}

function straightLine(from: Box, to: Box, along = 0.5) {
  const dx = to.x - from.x
  const dy = to.y - from.y
  const length = Math.hypot(dx, dy) || 1
  const ux = dx / length
  const uy = dy / length
  const start = borderPoint(from, dx, dy)
  const end = borderPoint(to, -dx, -dy)
  return {
    path: `M ${start.x.toFixed(1)} ${start.y.toFixed(1)} L ${end.x.toFixed(1)} ${end.y.toFixed(1)}`,
    // 树边标签靠近子节点一侧，避开父节点下方的状态说明。
    labelX: start.x + (end.x - start.x) * along,
    labelY: start.y + (end.y - start.y) * along - 4,
    arrow: arrowPoints(end, ux, uy),
  }
}

function curvedLine(from: Box, to: Box, bulge: number) {
  const dx = to.x - from.x
  const dy = to.y - from.y
  const length = Math.hypot(dx, dy) || 1
  const nx = -dy / length
  const ny = dx / length
  const control = { x: (from.x + to.x) / 2 + nx * bulge, y: (from.y + to.y) / 2 + ny * bulge }
  const start = borderPoint(from, control.x - from.x, control.y - from.y)
  const end = borderPoint(to, control.x - to.x, control.y - to.y)
  const tangent = Math.hypot(end.x - control.x, end.y - control.y) || 1
  return {
    path: `M ${start.x.toFixed(1)} ${start.y.toFixed(1)} Q ${control.x.toFixed(1)} ${control.y.toFixed(1)} ${end.x.toFixed(1)} ${end.y.toFixed(1)}`,
    labelX: (start.x + 2 * control.x + end.x) / 4,
    labelY: (start.y + 2 * control.y + end.y) / 4 - 4,
    arrow: arrowPoints(end, (end.x - control.x) / tangent, (end.y - control.y) / tangent),
  }
}

function loopLine(node: Box) {
  const x1 = node.x - node.width * 0.28
  const x2 = node.x + node.width * 0.28
  const y = node.y - node.height / 2
  return {
    path: `M ${x1.toFixed(1)} ${y.toFixed(1)} C ${x1.toFixed(1)} ${(y - 52).toFixed(1)} ${x2.toFixed(1)} ${(y - 52).toFixed(1)} ${x2.toFixed(1)} ${y.toFixed(1)}`,
    labelX: node.x,
    labelY: y - 42,
    arrow: arrowPoints({ x: x2, y }, 0, 1),
  }
}

type Positioned = { positions: Map<string, Point>; width: number; height: number }

function treePositions(nodes: GraphNode[], edges: GraphEdge[]): Positioned {
  // Reserve the caption even before a node becomes active, keeping the tree stable.
  const widths = new Map(nodes.map((n) => [n.id, Math.max(110, widthOf(n.label))]))
  const ids = new Set(nodes.map((n) => n.id))
  const children = new Map<string, { id: string; slot: string }[]>()
  const hasParent = new Set<string>()
  for (const edge of edges) {
    if (!ids.has(edge.from) || !ids.has(edge.to) || edge.from === edge.to) continue
    const list = children.get(edge.from) ?? []
    list.push({ id: edge.to, slot: edge.slot ?? '' })
    children.set(edge.from, list)
    hasParent.add(edge.to)
  }
  for (const list of children.values()) {
    if (list.some((child) => child.slot)) {
      const rank = (slot: string) => (slot === 'left' ? 0 : slot === 'right' ? 1 : 2)
      list.sort((a, b) => rank(a.slot) - rank(b.slot))
    }
  }
  const root = nodes.find((n) => !hasParent.has(n.id))?.id ?? nodes[0].id
  interface Subtree {
    items: { id: string; x: number; depth: number }[]
    width: number
    rootX: number
    maxDepth: number
  }
  const place = (id: string, depth: number, guard: Set<string>): Subtree => {
    const width = widths.get(id) ?? 42
    const list = (children.get(id) ?? []).filter((child) => !guard.has(child.id))
    if (!list.length) {
      return { items: [{ id, x: width / 2, depth }], width, rootX: width / 2, maxDepth: depth }
    }
    const next = new Set(guard)
    next.add(id)
    const items: { id: string; x: number; depth: number }[] = []
    const roots: number[] = []
    let offset = 0
    let maxDepth = depth
    const subs = list.map((child) => ({ slot: child.slot, sub: place(child.id, depth + 1, next) }))
    for (const { sub } of subs) {
      for (const item of sub.items) items.push({ id: item.id, x: item.x + offset, depth: item.depth })
      roots.push(offset + sub.rootX)
      offset += sub.width + GAP_X
      maxDepth = Math.max(maxDepth, sub.maxDepth)
    }
    const childrenWidth = offset - GAP_X
    let center: number
    if (subs.length === 1 && subs[0].slot === 'left') center = roots[0] + width / 2 + 18
    else if (subs.length === 1 && subs[0].slot === 'right') center = roots[0] - width / 2 - 18
    else center = (roots[0] + roots[roots.length - 1]) / 2
    items.push({ id, x: center, depth })
    const minX = Math.min(center - width / 2, 0)
    const maxX = Math.max(center + width / 2, childrenWidth)
    const shift = minX < 0 ? -minX : 0
    if (shift) for (const item of items) item.x += shift
    return { items, width: maxX - minX, rootX: center + shift, maxDepth }
  }
  const tree = place(root, 0, new Set())
  const inner = Math.max(MIN_W - PAD * 2, tree.width)
  const offsetX = PAD + (inner - tree.width) / 2
  const positions = new Map<string, Point>()
  for (const item of tree.items) {
    positions.set(item.id, {
      x: offsetX + item.x,
      y: PAD + NODE_H / 2 + item.depth * LEVEL_GAP,
    })
  }
  return {
    positions,
    width: inner + PAD * 2,
    height: Math.max(MIN_H, PAD * 2 + tree.maxDepth * LEVEL_GAP + NODE_H + 20),
  }
}

function linearPositions(nodes: GraphNode[], edges: GraphEdge[]): Positioned {
  const order = new Map(nodes.map((n, i) => [n.id, i]))
  const back = edges.filter((e) => (order.get(e.to) ?? 0) <= (order.get(e.from) ?? 0)).length
  let cursor = PAD
  const placed: { id: string; x: number }[] = []
  for (const node of nodes) {
    const width = widthOf(node.label)
    placed.push({ id: node.id, x: cursor + width / 2 })
    cursor += width + STEP_GAP
  }
  const total = cursor - STEP_GAP + PAD
  const width = Math.max(MIN_W, total)
  const shift = (width - total) / 2
  const top = PAD + 40
  const positions = new Map(placed.map((p) => [p.id, { x: p.x + shift, y: top }]))
  const height = Math.max(MIN_H, top + NODE_H / 2 + PAD + (back ? 100 : 20))
  return { positions, width, height }
}

function networkPositions(nodes: GraphNode[], edges: GraphEdge[]): Positioned {
  const count = nodes.length
  if (count === 1) {
    return { positions: new Map([[nodes[0].id, { x: MIN_W / 2, y: MIN_H / 2 }]]), width: MIN_W, height: MIN_H }
  }
  const maxWidth = Math.max(...nodes.map((n) => widthOf(n.label)))
  const radius = Math.max(72, (count * (maxWidth + 18)) / (2 * Math.PI))
  const loops = edges.some((e) => e.from === e.to && nodes.some((n) => n.id === e.from)) ? 56 : 0
  const half = radius + maxWidth / 2 + PAD + loops
  const center = Math.max(half, MIN_W / 2)
  const positions = new Map<string, Point>()
  nodes.forEach((node, i) => {
    const angle = -Math.PI / 2 + (i * 2 * Math.PI) / count
    positions.set(node.id, { x: center + radius * Math.cos(angle), y: center + radius * Math.sin(angle) })
  })
  return { positions, width: center * 2, height: Math.max(MIN_H, center * 2 + 14) }
}

export function layoutGraph(graph: DemoGraph): GraphLayoutResult {
  const layout = graph.layout === 'linear' || graph.layout === 'network' ? graph.layout : 'tree'
  const rawNodes = (graph.nodes ?? []).filter((node) => node && typeof node.id === 'string')
  const rawEdges = (graph.edges ?? []).filter((edge) => edge && typeof edge.from === 'string' && typeof edge.to === 'string')
  if (!rawNodes.length) {
    return { layout, nodes: [], edges: [], pointers: [], width: MIN_W, height: MIN_H, empty: true }
  }
  const positioned =
    layout === 'linear'
      ? linearPositions(rawNodes, rawEdges)
      : layout === 'network'
        ? networkPositions(rawNodes, rawEdges)
        : treePositions(rawNodes, rawEdges)
  const nodes: PlacedNode[] = rawNodes.map((node) => {
    const point = positioned.positions.get(node.id) ?? { x: MIN_W / 2, y: MIN_H / 2 }
    return {
      id: node.id,
      label: node.label ?? node.id,
      state: stateOf(node.state),
      note: node.note ?? '',
      x: point.x,
      y: point.y,
      width: widthOf(node.label ?? node.id),
      height: NODE_H,
    }
  })
  const byId = new Map(nodes.map((node) => [node.id, node]))
  const order = new Map(nodes.map((node, i) => [node.id, i]))
  let backOrdinal = 0
  const edges: PlacedEdge[] = []
  rawEdges.forEach((edge, i) => {
    const from = byId.get(edge.from)
    const to = byId.get(edge.to)
    if (!from || !to) return
    const isLoop = from.id === to.id
    const back = !isLoop && layout !== 'tree' && (order.get(to.id) ?? 0) < (order.get(from.id) ?? 0)
    let geometry: { path: string; labelX: number; labelY: number; arrow: string }
    if (isLoop) geometry = loopLine(from)
    else if (back && layout === 'linear') {
      const bulge = 60 + (backOrdinal % 4) * 16
      backOrdinal += 1
      const control = { x: (from.x + to.x) / 2, y: Math.max(from.y, to.y) + from.height / 2 + bulge }
      const start = borderPoint(from, control.x - from.x, control.y - from.y)
      const end = borderPoint(to, control.x - to.x, control.y - to.y)
      const tangent = Math.hypot(end.x - control.x, end.y - control.y) || 1
      geometry = {
        path: `M ${start.x.toFixed(1)} ${start.y.toFixed(1)} Q ${control.x.toFixed(1)} ${control.y.toFixed(1)} ${end.x.toFixed(1)} ${end.y.toFixed(1)}`,
        labelX: (start.x + 2 * control.x + end.x) / 4,
        labelY: (start.y + 2 * control.y + end.y) / 4 - 4,
        arrow: arrowPoints(end, (end.x - control.x) / tangent, (end.y - control.y) / tangent),
      }
    } else if (back) {
      backOrdinal += 1
      geometry = curvedLine(from, to, 30 + (backOrdinal % 3) * 10)
    } else geometry = straightLine(from, to, layout === 'tree' ? 0.62 : 0.5)
    const state = stateOf(edge.state)
    edges.push({
      key: `${edge.from}->${edge.to}:${i}`,
      from: edge.from,
      to: edge.to,
      state,
      slot: edge.slot ?? '',
      label: edge.label ?? '',
      dashed: state === 'waiting' || back,
      back,
      ...geometry,
    })
  })
  const grouped = new Map<string, string[]>()
  for (const pointer of graph.pointers ?? []) {
    if (!pointer || typeof pointer.name !== 'string') continue
    if (!byId.has(pointer.node)) continue
    const list = grouped.get(pointer.node) ?? []
    list.push(pointer.name)
    grouped.set(pointer.node, list)
  }
  const pointers: PlacedPointer[] = []
  for (const [nodeId, names] of grouped) {
    const node = byId.get(nodeId)!
    names.forEach((name, i) => {
      pointers.push({
        name,
        label: node.label,
        x: node.x + (i - (names.length - 1) / 2) * 34,
        y: node.y - node.height / 2 - 8,
      })
    })
  }
  return { layout, nodes, edges, pointers, width: positioned.width, height: positioned.height, empty: false }
}

export const NODE_GAP = GAP_X
export const NODE_HEIGHT = NODE_H
