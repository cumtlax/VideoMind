<script setup lang="ts">
import { PlayCircle } from 'lucide-vue-next'

defineProps<{
  artifact: { id: string; revision?: number; title?: string | null; source_label?: string | null }
  active?: boolean
}>()
const emit = defineEmits<{ (e: 'open'): void }>()
</script>

<template>
  <article class="viz-card" :class="{ active }">
    <div class="icon" aria-hidden="true"><PlayCircle /></div>
    <div class="text">
      <strong>{{ artifact.title || '动态演示' }}</strong>
      <small>
        演示<template v-if="artifact.revision"> · 第 {{ artifact.revision }} 版</template>
        <template v-if="artifact.source_label"> · {{ artifact.source_label }}</template>
      </small>
    </div>
    <button type="button" class="open" @click="emit('open')">{{ active ? '正在查看' : '打开演示' }}</button>
  </article>
</template>

<style scoped>
.viz-card {
  display: flex;
  align-items: center;
  gap: 10px;
  margin-top: 10px;
  padding: 10px 12px;
  border: 1px solid #dbe3ea;
  border-radius: 12px;
  background: #f8fafc;
}
.viz-card.active {
  border-color: #a5b4fc;
  background: #eef2ff;
}
.icon {
  color: #4f46e5;
  display: grid;
  place-items: center;
}
.icon svg {
  width: 22px;
  height: 22px;
}
.text {
  flex: 1;
  min-width: 0;
  display: grid;
  gap: 1px;
}
.text strong {
  font-size: 13px;
  color: #1e293b;
}
.text small {
  color: #64748b;
  font-size: 11px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.open {
  flex: none;
  padding: 5px 10px;
  border-radius: 8px;
  border: 1px solid #c7d2fe;
  background: #fff;
  color: #4338ca;
  font-size: 12px;
  cursor: pointer;
}
.open:hover {
  background: #eef2ff;
}
</style>
