<script setup lang="ts">
import type { ArrayCell, PointerMark } from './trace'
import PointerView from './PointerView.vue'

defineProps<{
  cells: ArrayCell[]
  pointers?: PointerMark[]
  caption?: string
}>()

const stateText: Record<string, string> = {
  in: '搜索区间内',
  excluded: '已排除',
  mid: '中点',
  compare: '比较中',
  found: '命中',
  used: '已使用',
  path: '当前路径',
  active: '当前操作',
  normal: '未使用',
}
</script>

<template>
  <div class="array-view">
    <p v-if="caption" class="caption">{{ caption }}</p>
    <div class="array-scroll" tabindex="0" :aria-label="caption || '数组动画'">
      <div class="array-track">
        <div class="pad" aria-hidden="true"></div>
        <div
          v-for="cell in cells"
          :key="cell.index"
          class="cell"
          :class="'state-' + cell.state"
          :aria-label="'下标 ' + cell.index + '，值 ' + cell.value + '，' + stateText[cell.state]"
        >
          <span class="index">{{ cell.index }}</span>
          <strong class="value">{{ cell.value }}</strong>
          <span class="mark" aria-hidden="true">{{
            cell.state === 'used' ? '✓' : cell.state === 'path' ? '●' : cell.state === 'found' ? '★' : cell.state === 'excluded' ? '×' : ''
          }}</span>
          <span class="badge">{{ cell.state === 'path' ? cell.label : stateText[cell.state] }}</span>
        </div>
        <div class="pad" aria-hidden="true"></div>
        <PointerView v-if="pointers?.length" :marks="pointers" />
      </div>
    </div>
  </div>
</template>

<style scoped>
.array-view {
  --cell: 62px;
  --gap: 10px;
  min-width: 0;
}
.caption {
  margin: 0 0 6px;
  color: var(--viz-muted);
  font-size: 12px;
}
.array-scroll {
  overflow-x: auto;
  padding: 2px 2px 4px;
}
.array-track {
  position: relative;
  display: flex;
  align-items: stretch;
  gap: var(--gap);
  padding-bottom: 72px;
  width: max-content;
  margin: 0 auto;
}
.pad {
  flex: none;
  width: var(--cell);
}
.cell {
  position: relative;
  flex: none;
  width: var(--cell);
  min-height: 74px;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 2px;
  border: 2px solid var(--viz-line);
  border-radius: 12px;
  background: var(--viz-content);
  color: var(--viz-ink);
  transition: background-color 0.2s ease, border-color 0.2s ease, transform 0.2s ease;
}
.index {
  position: absolute;
  top: 4px;
  left: 7px;
  font: 11px/1 ui-monospace, monospace;
  color: var(--viz-muted);
}
.value {
  font: 600 22px/1.2 'Segoe UI', sans-serif;
  font-variant-numeric: tabular-nums;
}
.mark {
  position: absolute;
  top: 3px;
  right: 6px;
  font-size: 11px;
  line-height: 1;
}
.badge {
  font-size: 10px;
  line-height: 1.2;
  color: var(--viz-muted);
  text-align: center;
  padding: 0 2px;
}
.state-in {
  border-color: var(--viz-visit);
  background: #eff6ff;
}
.state-excluded {
  border-color: var(--viz-excluded);
  background: var(--viz-excluded);
  color: #64748b;
  opacity: 0.75;
}
.state-mid {
  border-color: var(--viz-compare);
  background: #fef3c7;
}
.state-compare {
  border-color: var(--viz-compare);
  background: #fde68a;
}
.state-found {
  border-color: var(--viz-done);
  background: #d1fae5;
}
.state-used {
  border-color: var(--viz-excluded);
  background: #f1f5f9;
  color: #64748b;
}
.state-path {
  border-color: var(--viz-primary);
  background: #e0e7ff;
}
.state-active {
  border-color: var(--viz-compare);
  background: #fef3c7;
  transform: translateY(-2px);
}
@media (prefers-reduced-motion: reduce) {
  .cell {
    transition: none;
  }
}
</style>
