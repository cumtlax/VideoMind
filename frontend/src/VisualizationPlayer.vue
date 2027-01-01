<script setup lang="ts">
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import { ChevronLeft, ChevronRight, Pause, Play, RotateCcw } from 'lucide-vue-next'
import { framesFor, type Visualization } from './visualization'

const props = defineProps<{ spec: Visualization }>()
const frames = computed(() => framesFor(props.spec))
const index = ref(0)
const speed = ref(1)
const diagram = ref<HTMLElement>()
const playing = ref(false)
const frame = computed(() => frames.value[index.value])
const last = computed(() => frames.value.length - 1)
const empty = computed(() => frame.value.left > frame.value.right)
const count = computed(() => props.spec.values.length)
const width = computed(() => Math.max(440, count.value * 78))
const x = (i: number) => (width.value - count.value * 78) / 2 + i * 78
const position = (i: number) => frame.value.order?.indexOf(i) ?? i
const move = (i: number) => ({ transform: 'translateX(' + x(i) + 'px)' })
const kind = computed(() => ({
  sliding_window: '最短连续子数组', binary_search: '二分查找', bubble_sort: '冒泡排序', flow: '流程演示',
})[props.spec.kind])

let timer: number | undefined
function pause() {
  window.clearTimeout(timer)
  playing.value = false
}
function jump(i: number) {
  pause()
  index.value = Math.min(last.value, Math.max(0, i))
}
function schedule() {
  window.clearTimeout(timer)
  if (!playing.value) return
  timer = window.setTimeout(() => {
    index.value++
    if (index.value >= last.value) pause()
    else schedule()
  }, (props.spec.kind === 'flow' ? 3500 : 1800) / speed.value)
}
function toggle() {
  if (playing.value) return pause()
  if (index.value === last.value) index.value = 0
  playing.value = true
  schedule()
}
watch(speed, schedule)
// 窄屏下移动到当前操作的元素，宽窗口优先跟随正在移动的一端。
watch(index, (_now, before) => {
  const box = diagram.value
  if (!box || box.scrollWidth <= box.clientWidth) return
  const current = frame.value
  const focus = current.mid ?? (current.left !== frames.value[before]?.left ? current.left : current.right)
  const center = (x(focus) + 39) * box.scrollWidth / width.value
  box.scrollLeft = center - box.clientWidth / 2
}, { flush: 'post' })
// 同一条历史消息会随 SSE 刷新，只有演示内容改变时才回到第一步。
watch(() => JSON.stringify(props.spec), () => jump(0))
onBeforeUnmount(pause)
</script>

<template>
  <section class="demo" :aria-label="spec.title">
    <div class="heading">
      <strong>{{ kind }}</strong>
      <span>{{ index + 1 }} / {{ frames.length }}</span>
    </div>
    <div v-if="spec.kind === 'flow'" class="flow">
      <svg width="30" :height="44 * frames.length" aria-hidden="true">
        <path :d="'M15 22 V' + (44 * last + 22)" stroke="var(--line)" stroke-width="2" />
        <path :d="'M15 22 V' + (44 * index + 22)" stroke="var(--main)" stroke-width="2" />
        <circle v-for="(_, i) in frames" :key="i" cx="15" :cy="44*i+22" r="5"
          :fill="i <= index ? 'var(--main)' : '#cedbd6'" />
        <circle class="motion" cx="15" cy="22" r="10" fill="none" stroke="var(--main)"
          :style="{ transform: 'translateY(' + index * 44 + 'px)' }" />
      </svg>
      <button v-for="(step, i) in frames" :key="i" type="button" :aria-current="index === i ? 'step' : undefined"
        :title="step.label" @click="jump(i)">{{ step.label }}</button>
    </div>
    <template v-else>
      <div ref="diagram" class="diagram" tabindex="0" aria-label="数组动画">
        <svg :viewBox="'0 0 ' + width + ' 167'" :style="{ minWidth: count > 6 ? width * 0.68 + 'px' : '0', maxWidth: width + 'px' }"
          role="img" :aria-label="(frame.order ?? spec.values.map((_, i) => i)).map(i => spec.values[i]).join(', ') + '。' + frame.detail">
          <rect v-if="!empty" class="band" :x="x(frame.left)+1" y="40"
            :width="78*(frame.right-frame.left+1)-2" height="86" rx="13" />
          <g v-for="(value,i) in spec.values" :key="i" class="motion" :style="move(position(i))">
            <rect x="7" y="46" width="64" height="74" rx="9"
              :class="{ mid: frame.mid === i, sorted: position(i) >= (frame.fixed ?? count),
                inside: position(i) >= frame.left && position(i) <= frame.right }" />
            <text class="number" x="39" y="82">{{ value }}</text>
            <text class="index" x="39" y="107">{{ position(i) }}</text>
          </g>
          <template v-if="!empty && spec.kind !== 'bubble_sort'">
            <g class="motion" :style="move(frame.left)">
              <path d="M23 3H55V26H45L39 34L33 26H23Z" fill="#3859ab"/>
              <text class="pin" x="39" y="21">L</text>
            </g>
            <g class="motion" :style="move(frame.right)">
              <path d="M23 141H33L39 133L45 141H55V164H23Z" fill="#a64c10"/>
              <text class="pin" x="39" y="159">R</text>
            </g>
          </template>
        </svg>
      </div>
      <div class="stats">
        <span v-for="stat in frame.stats" :key="stat">{{ stat }}</span>
      </div>
    </template>
    <div class="explain" aria-live="polite" aria-atomic="true">
      <strong>{{ frame.label }}</strong>
      <div>{{ frame.detail }}</div>
    </div>
    <input type="range" :value="index" min="0" :max="last" aria-label="演示进度"
      :aria-valuetext="'第 ' + (index+1) + ' 步，共 ' + frames.length + ' 步'"
      @input="jump(($event.target as HTMLInputElement).valueAsNumber)" />
    <div class="controls">
      <button type="button" :disabled="index === 0" aria-label="上一步" title="上一步" @click="jump(index-1)"><ChevronLeft/></button>
      <button type="button" class="primary" @click="toggle">
        <Pause v-if="playing"/><RotateCcw v-else-if="index === last"/><Play v-else/>
        {{ playing ? '暂停' : index === last ? '重播' : '播放' }}
      </button>
      <button type="button" :disabled="index === last" aria-label="下一步" title="下一步" @click="jump(index+1)"><ChevronRight/></button>
      <select v-model.number="speed" aria-label="播放速度">
        <option v-for="rate in [0.5, 1, 1.5, 2]" :key="rate" :value="rate">{{ rate }}×</option>
      </select>
    </div>
  </section>
</template>

<style scoped>
.demo {
  max-width: 42rem;
  padding: clamp(10px, 2vw, 20px);
  margin: 12px 0;
  border: 1px solid var(--line);
  border-radius: 16px;
  font-size: .92rem;
  font-variant-numeric: tabular-nums;
}
.heading, .stats, .controls { display:flex; align-items:center; gap:8px; flex-wrap:wrap }
.heading {justify-content:space-between; color:var(--main)}
.heading span {color:var(--muted);font-size:.88em}
.diagram {overflow-x:auto;margin:12px 0}
.diagram svg {display:block; width:100%;height:auto;margin:auto}
rect {fill:#f2f5f4}
rect.inside {fill:#edfff7}
rect.sorted {fill:#cbefdb}
rect.mid {fill:#ffdfa1}
.band {fill:#c5efdc;stroke:var(--main)}
text {text-anchor:middle;fill:var(--ink)}
.number {font:600 24px 'Segoe UI',sans-serif}
.index {font:15px monospace;fill:#526960}
.pin {fill:#fff;font:bold 17px monospace}
.stats {justify-content:space-between; font-size:.94em; color:#405e56}
.explain {background:#eff8f4;border-left:3px solid var(--main);padding:10px 13px;margin:12px 0;border-radius:0 8px 8px 0}
.explain strong {display:block;color:#075d47;margin-bottom:3px}
.flow {position:relative;padding-left:34px;margin:10px 0}
.flow svg {position:absolute;inset:0 auto auto 0;width:30px;height:100%}
.flow button {display:block;text-align:left;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;width:100%;height:44px}
.flow button[aria-current] {background:var(--soft);color:var(--main);font-weight:600}
input[type=range] {accent-color:var(--main);padding:0;margin:0 0 10px;cursor:pointer;border:0}
.controls {justify-content:center}
.controls button,.controls select {min-height:36px;border:1px solid var(--line);padding:6px 9px;border-radius:9px}
.controls select {font:inherit;background:white;color:inherit;cursor:pointer}
.controls .primary {min-width:5.4em;border-color:var(--main)}
.controls .primary svg {width:15px;height:15px}
@media(prefers-reduced-motion:no-preference) {
  .motion {transition:transform .35s ease}
  .band {transition:x .35s ease,width .35s ease}
  rect {transition:fill .28s ease}
}
</style>
