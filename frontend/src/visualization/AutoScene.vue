<script setup lang="ts">
import { computed, ref, watch, nextTick } from 'vue'
import type { DemoFrame } from './types'

const props = defineProps<{ frame: Pick<DemoFrame, 'values' | 'pointers' | 'region' | 'highlight'>; layout: string; columns?: number }>()
const cells = computed(() => props.frame.values || [])
const plot = ref<HTMLElement>()
watch(cells, async (after, before) => {
  if (!plot.value || props.layout !== 'array' || after.length !== before.length ||
      window.matchMedia('(prefers-reduced-motion: reduce)').matches) return
  const changed = after.flatMap((v, i) => v === before[i] ? [] : [i])
  const [a, b] = changed
  if (changed.length !== 2 || after[a] !== before[b] || after[b] !== before[a]) return
  await nextTick()
  const tiles = plot.value?.querySelectorAll<HTMLElement>('.tile')
  if (!tiles?.[a] || !tiles[b]) return
  const dx = tiles[b].parentElement!.offsetLeft - tiles[a].parentElement!.offsetLeft
  for (const [i, delta] of [[a, dx], [b, -dx]]) {
    tiles[i].animate([{ transform: 'translateX(' + delta + 'px)' },
      { transform: 'translate(' + delta / 2 + 'px,' + (delta > 0 ? -16 : 16) + 'px)' },
      { transform: 'none' }], { duration: 320, easing: 'ease-in-out' })
  }
})
const bars = computed(() => props.layout === 'bars')
const cols = computed(() => props.layout === 'grid' ? props.columns || 1 : cells.value.length)
const peak = computed(() => Math.max(1, ...cells.value.map(Number)))
const scale = (n: number) => 100 * n / peak.value + '%'
const pointers = computed(() => Object.entries(props.frame.pointers || {}))
const labels = (i: number) => pointers.value.filter(([, n]) => n === i).map(([label]) => label)
const fill = computed(() => {
  const range = props.frame.region
  if (!range || !bars.value) return
  const [start, end, height] = range
  return { left: (start + .5) * 100 / cols.value + '%',
    width: (end - start) * 100 / cols.value + '%', height: 155 * height / peak.value + 'px' }
})
</script>

<template>
  <div class="canvas" :class="{ sequence: layout === 'array' }">
    <div v-if="fill && frame.region" class="region-label">区间 [{{ frame.region[0] }}, {{ frame.region[1] }}] · 高度 {{ frame.region[2] }}</div>
    <p v-if="!cells.length">∅</p>
    <div v-else ref="plot" class="plot" :class="{ bars }" :style="{ gridTemplateColumns: 'repeat(' + cols + ', minmax(var(--cell-width, 54px), 1fr))' }">
      <div v-for="(value, i) in cells" :key="i" class="cell"
           :class="{ marked: frame.region ? (i === frame.region[0] || i === frame.region[1]) : (frame.highlight?.includes(i) ?? labels(i).length > 0) }">
        <div class="tags"><b v-for="tag in labels(i)" :key="tag">{{ tag }}</b></div>
        <div v-if="bars" class="column">
          <div v-if="i === 0 && fill" class="fill" :style="fill"></div>
          <span class="bar" :style="{ height: scale(Number(value)) }"><strong>{{ value }}</strong></span>
        </div>
        <strong v-else :key="value" class="tile">{{ value }}</strong>
        <small>{{ i }}</small>
      </div>
    </div>
  </div>
</template>

<style scoped>
.region-label { font-size: 13px; color: #135c9b; text-align: center; margin-bottom: 12px; }
.canvas { overflow: auto; padding: 8px 0; }
.plot { display: grid; position: relative; width: 100%; min-width: min-content; row-gap: 12px; }
.cell { display: grid; grid-template-rows: minmax(24px, 1fr) auto auto; text-align: center; min-width: 0; color: #294560; }
.tags { align-self: end; display: grid; justify-items: center; gap: 2px; margin-bottom: 8px; }
.tags b { background: transparent; color: #0673df; border-radius: 5px; padding: 3px; max-width: 100%; font: 600 12px monospace; overflow-wrap: anywhere; }
.tile { display: grid; place-items: center; min-height: 62px; box-shadow:0 4px 9px #2945600d; padding: 4px; margin: 0 3px; border: 1px solid #cbd9e7; border-radius: 9px; background: #fff; overflow-wrap: anywhere; font: 600 20px monospace; }
.sequence { --cell-width: 46px; padding: 5px 0; }
.sequence .cell { grid-template-rows: 1fr auto auto; }
.sequence .tags { margin-bottom: 4px; }
.sequence .tags:empty { margin: 0; }
.sequence .tile { min-height: 52px; font-size: 17px; }
.sequence small { margin-top: 5px; }
.marked .tile { background: #e0efff; border-color: #1385f9; color: #075abd; box-shadow:0 8px 18px #298cff27; }
small { margin-top: 7px; height: 14px; font: 12px monospace; color: #607389; }
.column { height: 155px; margin-top: 25px; border-bottom: 1px solid #b0c7dc; display: flex; align-items: end; justify-content: center; }
.bar { position: relative; width: 24%; max-width: 26px; background: #526c85; border-radius: 4px 4px 0 0; }
.bar strong { position: absolute; bottom: 100%; padding-bottom: 4px; left: 50%; transform: translateX(-50%); font: bold 15px monospace; }
.marked .bar { background: #df5634; color: #b63316; }
.fill { position: absolute; bottom: 22px; background: linear-gradient(#3ba6fa88, #2579e133); border-top: 2px solid #228ae8; }
@media (prefers-reduced-motion:no-preference) {
  .bar,.fill,.tile { transition: all .32s ease; }
  .tile,.tags b { animation: reveal .25s ease-out; }
  @keyframes reveal { from { opacity: .3; transform: translateY(-6px); } }
}
</style>
