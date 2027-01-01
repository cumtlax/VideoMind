<script setup lang="ts">
import { computed, nextTick, ref, watch } from 'vue'
import type { DemoCode } from './types'

const props = defineProps<{ code: DemoCode; activeLineId?: string | null }>()
const lines = computed(() => props.code.text.split('\n'))
const active = computed(() => (props.activeLineId ? props.code.lines[props.activeLineId] ?? 0 : 0))
const box = ref<HTMLElement>()

watch(active, async (line) => {
  await nextTick()
  if (!line || !box.value) return
  box.value.querySelector<HTMLElement>(`[data-line="${line}"]`)?.scrollIntoView({ block: 'nearest' })
})

const lineState = (number: number) => (number === active.value ? 'active' : number < active.value ? 'past' : '')
</script>

<template>
  <figure class="code">
    <figcaption>
      模板代码
      <code>{{ code.ref }}</code>
    </figcaption>
    <div ref="box" class="code-scroll" tabindex="0" aria-label="模板代码，高亮当前执行行">
      <div v-for="(line, i) in lines" :key="i" class="line" :class="lineState(i + 1)" :data-line="i + 1">
        <span class="no" aria-hidden="true">{{ i + 1 }}</span>
        <pre>{{ line || ' ' }}</pre>
      </div>
    </div>
  </figure>
</template>

<style scoped>
.code {
  margin: 0;
  min-width: 0;
  min-height: 0;
  display: flex;
  flex-direction: column;
}
figcaption {
  display: flex;
  justify-content: space-between;
  gap: 8px;
  font-size: 12px;
  color: var(--viz-muted);
  margin-bottom: 4px;
}
figcaption code {
  font-family: ui-monospace, monospace;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.code-scroll {
  overflow: auto;
  background: #fff;
  border: 1px solid var(--viz-line);
  border-radius: 8px;
  padding: 5px 0;
  max-height: 250px;
  font: 12.5px/1.65 ui-monospace, SFMono-Regular, Consolas, monospace;
}
.line {
  display: flex;
  gap: 8px;
  padding: 0 8px;
  border-left: 3px solid transparent;
  white-space: pre;
}
.line.active {
  background: #eef2ff;
  border-left-color: var(--viz-primary);
}
.line.past {
  color: #64748b;
}
.no {
  width: 20px;
  text-align: right;
  color: var(--viz-muted);
  user-select: none;
  flex: none;
}
pre {
  margin: 0;
  font: inherit;
  color: inherit;
  background: none;
  padding: 0;
  white-space: pre;
}
</style>
