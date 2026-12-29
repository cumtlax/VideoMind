<script setup lang="ts">
import { computed } from 'vue'
import { CircleCheck, CircleAlert, Clock3, LoaderCircle } from 'lucide-vue-next'
import type { Video } from './api'
const { video } = defineProps<{ video: Video }>()
const stageNames: Record<string, string> = {
  PREPARING: '检查视频来源',
  ACQUIRING: '获取字幕或音轨',
  READING_SUBTITLES: '处理字幕',
  ANALYZING_FRAMES: '分析画面与文字',
  TRANSCRIBING: '转写语音',
  INDEXING: '建立检索索引',
}
const states: Record<string, string> = {
  PENDING: '排队等待解析',
  READY: '解析完成',
  FAILED: '解析失败',
  CANCELLED: '解析已取消',
  RETRYING: '等待重试',
}
const failed = computed(() => ['FAILED', 'CANCELLED'].includes(video.status))
const ready = computed(() => video.status === 'READY')
const label = computed(
  () => states[video.status] || stageNames[video.current_stage || ''] || '正在处理视频',
)
const percent = computed(() =>
  ready.value
    ? 100
    : video.total_parts > 0
      ? Math.max(0, Math.min(100, Math.floor((1000 * video.completed_parts) / video.total_parts) / 10))
      : null,
)
</script>

<template>
  <section class="processing" :class="{ failed }" aria-label="视频解析进度">
    <div role="status">
      <CircleAlert v-if="failed" /><CircleCheck v-else-if="ready" /><Clock3
        v-else-if="states[video.status]"
      /><LoaderCircle v-else class="spin" />
      <strong>{{ label }}</strong>
      <span v-if="percent !== null">{{ percent }}%</span>
    </div>
    <progress v-if="percent !== null" :value="percent" max="100" :aria-label="label"></progress>
    <progress v-else-if="!failed" :aria-label="label"></progress>
    <small v-if="video.total_parts && !ready"
      >已完成 {{ video.completed_parts }} / {{ video.total_parts }} 段<span
        v-if="video.status === 'PARTIAL'"
      >
        · 可提问已解析部分</span
      ></small
    >
    <small v-else-if="failed">请检查视频来源后重新提交</small>
    <small v-else-if="!ready">等待确定总分段数</small>
  </section>
</template>
<style scoped>
.processing {
  padding: 0 9px;
  color: var(--main);
  font-size: 13px;
}
.processing.failed {
  color: #a8422d;
}
.processing div {
  display: flex;
  align-items: center;
  gap: 7px;
}
.processing div span {
  margin-left: auto;
  font-variant-numeric: tabular-nums;
}
.processing svg {
  width: 16px;
  height: 16px;
}
progress {
  display: block;
  width: 100%;
  height: 5px;
  margin: 7px 0 4px;
  accent-color: currentColor;
  color: inherit;
}
small {
  font-size: 12px;
}
@media (prefers-reduced-motion: no-preference) {
  .spin {
    animation: spin 1.2s linear infinite;
  }
}
@keyframes spin {
  to {
    transform: rotate(360deg);
  }
}
</style>
