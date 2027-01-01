<script setup lang="ts">
defineProps<{
  marks: { label: string; index: number }[]
}>()

function left(index: number) {
  return `calc(var(--cell) + var(--gap) + ${index} * (var(--cell) + var(--gap)) + var(--cell) / 2)`
}
function row(label: string) {
  // 同一位置重合的指针分层显示（L / mid / R）。
  const order = ['L', 'mid', 'R']
  return order.indexOf(label)
}
</script>

<template>
  <div class="pointers" aria-hidden="true">
    <span
      v-for="mark in marks"
      :key="mark.label + mark.index"
      class="pointer"
      :class="'p-' + mark.label"
      :style="{ left: left(mark.index), top: row(mark.label) * 22 + 'px' }"
      ><i></i>{{ mark.label }}</span
    >
  </div>
</template>

<style scoped>
.pointers {
  position: absolute;
  left: 0;
  right: 0;
  bottom: 0;
  pointer-events: none;
  height: 66px;
}
.pointer {
  position: absolute;
  transform: translateX(-50%);
  display: inline-flex;
  align-items: center;
  gap: 3px;
  padding: 1px 6px;
  border-radius: 7px;
  font: 600 12px/1.4 ui-monospace, monospace;
  color: #fff;
  white-space: nowrap;
}
.pointer i {
  width: 0;
  height: 0;
  border-left: 4px solid transparent;
  border-right: 4px solid transparent;
  border-bottom: 5px solid currentColor;
}
.p-L {
  background: var(--viz-visit);
}
.p-mid {
  background: var(--viz-compare);
  color: #3b2600;
}
.p-R {
  background: #b45309;
}
</style>
