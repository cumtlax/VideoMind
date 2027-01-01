<script setup lang="ts">
import { computed } from 'vue'

const props = defineProps<{
  results: unknown[]
  count: number
}>()
const shown = computed(() => props.results.slice(0, Math.max(0, props.count)))
const text = (item: unknown) => (Array.isArray(item) ? '[' + item.join(', ') + ']' : String(item))
</script>

<template>
  <figure class="results">
    <figcaption>
      已保存结果
      <span>{{ count }} / {{ results.length }}</span>
    </figcaption>
    <div class="chips" aria-live="polite">
      <span v-for="(item, i) in shown" :key="i" class="chip" :class="{ newest: i === shown.length - 1 && count > 0 }">
        {{ text(item) }}
      </span>
    </div>
  </figure>
</template>

<style scoped>
.results {
  margin: 0;
  min-width: 0;
}
figcaption {
  display: flex;
  justify-content: space-between;
  font-size: 12px;
  color: var(--viz-muted);
  margin-bottom: 4px;
}
figcaption span {
  font-variant-numeric: tabular-nums;
  color: var(--viz-primary);
  font-weight: 600;
}
.chips {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
  max-height: 58px;
  overflow: auto;
}
.chip {
  font: 12px/1.4 ui-monospace, monospace;
  padding: 2px 6px;
  border: 1px solid var(--viz-line);
  border-radius: 6px;
  background: #fff;
  white-space: nowrap;
}
.chip.newest {
  border-color: var(--viz-done);
  background: #d1fae5;
  color: #065f46;
}
</style>
