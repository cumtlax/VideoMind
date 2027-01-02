<script setup lang="ts">
// 通用节点关系图：只用 SVG 元素绑定属性与文本插值，模型字符串不进入 HTML 或事件。
import { computed, nextTick, watch, ref } from 'vue'
import { Minus, Plus, Scan } from 'lucide-vue-next'
import type { DemoGraph, GraphState } from './types'
import { fitText, layoutGraph, NODE_GAP, wrapText } from './graph'

const props = defineProps<{ graph: DemoGraph; step: number }>()

const STATE_TEXT: Record<GraphState, string> = { default: '', active: '当前', waiting: '等待', done: '完成', error: '错误' }
const CAPTION_SIZE = 11

const layout = computed(() => layoutGraph(props.graph))
const viewport = ref<HTMLElement>()
const zoom = ref(1)
const sizes = [0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4, 6, 8]
// 100% 同时适配面板宽度和可视高度，小图不额外拉伸。
const width = computed(() => {
  const { width, height } = layout.value
  const k = zoom.value
  return `min(${100 * k}%, ${Math.max(width, 500) * k}px, ${56 * k * width / height}dvh)`
})

async function scaleTo(value: number) {
  const el = viewport.value
  if (!el || !value) return
  const x = (el.scrollLeft + el.clientWidth / 2) / el.scrollWidth
  const y = (el.scrollTop + el.clientHeight / 2) / el.scrollHeight
  zoom.value = value
  await nextTick()
  el.scrollLeft = x * el.scrollWidth - el.clientWidth / 2
  el.scrollTop = y * el.scrollHeight - el.clientHeight / 2
}

let drag: { x: number; y: number } | undefined
function startDrag(event: PointerEvent) {
  const el = viewport.value
  if (!el || event.button !== 0 || event.pointerType !== 'mouse' || zoom.value <= 1) return
  el.setPointerCapture(event.pointerId)
  drag = { x: el.scrollLeft + event.clientX, y: el.scrollTop + event.clientY }
}
function pan(event: PointerEvent) {
  const el = viewport.value
  if (!drag || !el?.hasPointerCapture(event.pointerId)) return
  el.scrollLeft = drag.x - event.clientX
  el.scrollTop = drag.y - event.clientY
}

const motion = ref<{ path: string; returning: boolean }>()
watch(() => [props.step, props.graph] as const, ([step, graph], [last, previous]) => {
  motion.value = undefined
  if (step !== last + 1 || window.matchMedia('(prefers-reduced-motion: reduce)').matches) return
  const { edges } = layout.value
  const entered = graph.nodes.find(n => n.state === 'active' && previous.nodes.some(p => p.id === n.id && p.state !== 'active'))
  const returned = graph.nodes.find(n => n.state === 'done' && previous.nodes.some(p => p.id === n.id && p.state === 'active'))
  const edge = edges.find(e => e.to === (returned ?? entered)?.id)
  if (edge && graph.layout === 'tree') motion.value = { path: edge.path, returning: !!returned }
})
const emptyText = computed(() => (layout.value.layout === 'tree' ? '空树' : '空图'))
const nodes = computed(() => layout.value.nodes.map((node) => {
  const state = STATE_TEXT[node.state]
  const caption = node.note.startsWith(state) ? node.note : [state, node.note].filter(Boolean).join(' · ')
  return {
    ...node,
    text: fitText(node.label, node.width - 16),
    caption: caption ? wrapText(caption, Math.max(node.width + NODE_GAP - 16, 110), CAPTION_SIZE, 2) : [],
  }
}))
const edges = computed(() => layout.value.edges.map((edge) => ({
  ...edge,
  text: edge.label ? fitText(edge.label, 96, 11) : '',
})))
const pointers = computed(() => layout.value.pointers.map((pointer) => ({
  ...pointer,
  text: fitText(pointer.name, 54, 11),
})))
const summary = computed(() => `节点关系图：${layout.value.nodes.length} 个节点，${layout.value.edges.length} 条边`)
</script>

<template>
  <div class="graph-wrap">
    <div v-if="layout.empty" class="graph-empty" role="img" :aria-label="emptyText">
      <span>{{ emptyText }}</span>
    </div>
    <template v-else>
      <div class="zoom" role="group" aria-label="图形缩放">
        <button type="button" aria-label="缩小图形" :disabled="zoom === sizes[0]" @click="scaleTo(sizes[sizes.indexOf(zoom) - 1])"><Minus /></button>
        <span aria-live="polite">{{ Math.round(zoom * 100) }}%</span>
        <button type="button" aria-label="放大图形" :disabled="zoom === sizes[sizes.length - 1]" @click="scaleTo(sizes[sizes.indexOf(zoom) + 1])"><Plus /></button>
        <button type="button" title="适配画布" @click="scaleTo(1)"><Scan />适配</button>
      </div>
      <div ref="viewport" class="graph-scroll" :class="{ enlarged: zoom > 1 }"
        @pointerdown="startDrag" @pointermove="pan" @lostpointercapture="drag = undefined">
        <svg class="graph-svg" :viewBox="`0 0 ${layout.width} ${layout.height}`" role="img" :aria-label="summary"
          :style="{ width }">
          <g class="edges">
            <g v-for="edge in edges" :key="edge.key" class="edge" :class="['edge-' + edge.state, { dashed: edge.dashed }]">
              <path :d="edge.path" fill="none" />
              <polygon :points="edge.arrow" />
              <text v-if="edge.text" class="edge-label" :x="edge.labelX" :y="edge.labelY" text-anchor="middle">{{ edge.text }}</text>
            </g>
          </g>
          <circle v-if="motion" :key="step" r="4" :fill="motion.returning ? '#12834c' : '#086bda'">
            <animateMotion :path="motion.path" :keyPoints="motion.returning ? '1;0' : '0;1'"
              keyTimes="0;1" calcMode="linear" dur=".36s" fill="freeze" />
            <animate attributeName="opacity" values="1;1;0" dur=".38s" fill="freeze" />
          </circle>
          <g class="nodes">
            <g v-for="node in nodes" :key="node.id" class="node" :class="'node-' + node.state"
              :transform="`translate(${node.x.toFixed(1)} ${node.y.toFixed(1)})`">
              <title>{{ node.label }}{{ node.note ? ' · ' + node.note : '' }}</title>
              <rect v-if="node.state === 'error'" class="halo" :x="-node.width / 2 - 5" :y="-node.height / 2 - 5"
                :width="node.width + 10" :height="node.height + 10" rx="13" />
              <rect class="box" :x="-node.width / 2" :y="-node.height / 2" :width="node.width" :height="node.height" rx="10" />
              <text class="label" x="0" y="0" text-anchor="middle" dominant-baseline="central">{{ node.text }}</text>
              <text v-if="node.caption.length" class="caption" x="0" :y="node.height / 2 + 15" text-anchor="middle">
                <tspan v-for="(line, i) in node.caption" :key="i" x="0" :dy="i === 0 ? 0 : 13">{{ line }}</tspan>
              </text>
            </g>
          </g>
          <g class="pointers">
            <g v-for="pointer in pointers" :key="pointer.name" class="pointer"
              :style="{ transform: 'translate(' + pointer.x + 'px,' + pointer.y + 'px)' }">
              <text text-anchor="middle">{{ pointer.text }} ↓</text>
            </g>
          </g>
        </svg>
      </div>
    </template>
  </div>
</template>

<style scoped>
.graph-wrap { min-width:0; display:grid; grid-template-columns:minmax(0,1fr); gap:6px }
.zoom { justify-self:end; display:flex; align-items:center; flex-wrap:wrap; background:#ffffffd9; border:1px solid var(--viz-line); border-radius:10px; color:#36577d; font:13px system-ui }
.zoom button { padding:7px; border-radius:8px; gap:4px; cursor:pointer }
.zoom button:hover:not(:disabled) { color:#086bda; background:#e5f2ff }
.zoom button:last-child { border-left:1px solid var(--viz-line); border-radius:0 9px 9px 0; padding-inline:10px }
.zoom svg { width:16px; height:16px }
.zoom span { min-width:44px; text-align:center; font-variant-numeric:tabular-nums }
.graph-scroll { overflow:auto; max-height:56dvh; }
.graph-scroll.enlarged { cursor:grab; user-select:none }
.graph-scroll.enlarged:active { cursor:grabbing }
.graph-svg { display:block; height:auto; margin:0 auto; }
.graph-empty { display: grid; place-items: center; min-height: 132px; width: 100%; border: 1px dashed #b8c8da; border-radius: 12px; background: #ffffffb0; color: #526985; font-size: 15px; }
.edge path, .edge polygon { stroke-linecap: round; stroke-linejoin: round; }
.edge-default path { stroke: #9fb3c8; stroke-width: 1.6; }
.edge-default polygon { fill: #9fb3c8; }
.edge-active path { stroke: #0b6fd6; stroke-width: 2.4; }
.edge-active polygon { fill: #0b6fd6; }
.edge-waiting path { stroke: #94a3b8; stroke-width: 1.6; }
.edge-waiting polygon { fill: #94a3b8; }
.edge-done path { stroke: #1d9a5e; stroke-width: 2; }
.edge-done polygon { fill: #1d9a5e; }
.edge-error path { stroke: #d53b31; stroke-width: 2.2; }
.edge-error polygon { fill: #d53b31; }
.edge.dashed path { stroke-dasharray: 5 4; }
.edge-label { font: 11px system-ui, sans-serif; fill: #3f5670; paint-order: stroke; stroke: #f7fbff; stroke-width: 3px; stroke-linejoin: round; }
.edge-active .edge-label { fill: #0754a6; font-weight: 600; }
.edge-error .edge-label { fill: #b3261e; font-weight: 600; }
.node .box { fill: #fff; stroke: #9fb3c8; stroke-width: 1.5; }
.node .label { font: 600 13.5px system-ui, sans-serif; fill: #142943; }
.node .caption { font: 11px system-ui, sans-serif; fill: #57697f; paint-order: stroke; stroke: #f7fbff; stroke-width: 3px; stroke-linejoin: round; }
.node-waiting .box { fill: #f4f7fb; stroke: #8a9bb0; stroke-width: 1.6; stroke-dasharray: 5 4; }
.node-waiting .caption { fill: #64748b; }
.node-active .box { fill: #e3f1ff; stroke: #0b6fd6; stroke-width: 2.6; }
.node-active .label { fill: #064a96; }
.node-active .caption { fill: #0754a6; font-weight: 600; }
.node-done .box { fill: #e7f8ef; stroke: #1d9a5e; stroke-width: 2; }
.node-done .label { fill: #135c3d; }
.node-done .caption { fill: #1d7a4c; }
.node-error .box { fill: #ffeceb; stroke: #d53b31; stroke-width: 2.4; }
.node-error .label { fill: #8c1d18; }
.node-error .caption { fill: #b3261e; font-weight: 600; }
.node-error .halo { fill: none; stroke: #d53b31; stroke-width: 1.2; stroke-dasharray: 3 3; }
.pointer text { font: 600 11px ui-monospace, monospace; fill: #0b6fd6; paint-order: stroke; stroke: #ffffff; stroke-width: 3px; stroke-linejoin: round; }
@media (prefers-reduced-motion: no-preference) {
  .pointer { transition: transform .28s ease; }
  .node .box, .node .label, .node .caption, .edge path, .edge polygon, .edge-label { transition: fill .22s ease, stroke .22s ease, stroke-width .22s ease, opacity .22s ease; }
}
</style>
