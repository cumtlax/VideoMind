<script setup lang="ts">
import { computed, ref } from 'vue'
import { CircleCheck, CircleAlert, Clock3, LoaderCircle, Pause, Play } from 'lucide-vue-next'
import { api, type Video } from './api'
const { video } = defineProps<{ video: Video }>()
const emit = defineEmits(['changed'])
const busy = ref(false)
const error = ref('')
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
  PAUSED: '已暂停',
}
const failed = computed(() => ['FAILED', 'CANCELLED'].includes(video.status))
const ready = computed(() => video.status === 'READY')
const warning = computed(() => ready.value && !!video.error_message)
const paused = computed(() => video.status === 'PAUSED')
const canPause = computed(() =>
  ['PENDING', 'PROCESSING', 'PARTIAL', 'RETRYING'].includes(video.status),
)
const label = computed(
  () => warning.value ? '部分资料不完整' : states[video.status] || stageNames[video.current_stage || ''] || '正在处理视频',
)
const percent = computed(() =>
  ready.value
    ? 100
    : video.total_parts > 0
      ? Math.max(0, Math.min(100, Math.floor((1000 * video.completed_parts) / video.total_parts) / 10))
      : null,
)
function parseDuration(ms: number) {
  if (ms < 1000) return Math.max(0, Math.round(ms)) + ' 毫秒'
  const seconds = Math.round(ms / 1000)
  if (seconds < 60) return seconds + ' 秒'
  const minutes = Math.floor(seconds / 60)
  const rest = seconds % 60
  return minutes + ' 分' + (rest ? ' ' + rest + ' 秒' : '')
}
const parseTime = computed(() =>
  typeof video.parse_ms === 'number' && video.parse_ms >= 0 ? parseDuration(video.parse_ms) : '',
)
async function control(action: 'pause' | 'resume') {
  if (busy.value) return
  busy.value = true
  error.value = ''
  try {
    await (action === 'pause'
      ? api.pauseVideo(video.id, video.task_id)
      : api.resumeVideo(video.id, video.task_id))
    emit('changed')
  } catch (e) {
    error.value =
      (e as { status?: number }).status === 409
        ? '任务状态已变化，请刷新后重试。'
        : e instanceof Error
          ? e.message
          : '操作失败，请稍后重试。'
  } finally {
    busy.value = false
  }
}
</script>

<template>
  <section class="processing" :class="{ failed, warning }" aria-label="视频解析进度">
    <div role="status">
      <CircleAlert v-if="failed || warning" /><CircleCheck v-else-if="ready" /><Pause v-else-if="paused" /><Clock3
        v-else-if="states[video.status]"
      /><LoaderCircle v-else class="spin" />
      <strong>{{ label }}</strong>
      <span v-if="percent !== null">{{ percent }}%</span>
      <button
        v-if="canPause"
        type="button"
        class="control"
        :disabled="busy"
        @click.stop="control('pause')"
      >
        <Pause />{{ busy ? '…' : '暂停' }}
      </button>
      <button
        v-else-if="paused"
        type="button"
        class="control"
        :disabled="busy"
        @click.stop="control('resume')"
      >
        <Play />{{ busy ? '…' : '继续' }}
      </button>
    </div>
    <progress v-if="percent !== null" :value="percent" max="100" :aria-label="label"></progress>
    <progress v-else-if="!failed && !paused" :aria-label="label"></progress>
    <small v-if="parseTime" class="parse-time">解析用时 {{ parseTime }}</small>
    <small v-if="error" class="error" role="alert">{{ error }}</small>
    <small v-else-if="warning || (video.status === 'RETRYING' && video.error_message)" class="detail" role="status">
      {{ video.error_message }}
    </small>
    <small v-else-if="video.status === 'FAILED'" class="error" role="alert">
      {{ video.error_message || '解析失败，请检查视频来源后重新提交。' }}
    </small>
    <small v-if="video.total_parts && !ready"
      >已完成 {{ video.completed_parts }} / {{ video.total_parts }} 段<span
        v-if="video.status === 'PARTIAL'"
      >
        · 可提问已解析部分</span
      ></small
    >
    <small v-else-if="!ready && !paused && !failed">等待确定总分段数</small>
  </section>
</template>
<style scoped>
.processing {
  padding: 0 9px;
  color: var(--main);
  font-size: 13px;
}
.processing.warning, .processing .detail {
  color: #875100;
}
.processing .detail, .processing .error {
  display: block;
  white-space: normal;
  overflow-wrap: anywhere;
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
.control {
  display: inline-flex;
  align-items: center;
  gap: 3px;
  padding: 2px 7px;
  border: 1px solid var(--line);
  border-radius: 6px;
  background: #fff;
  color: var(--main);
  font-size: 12px;
  line-height: 1.4;
}
.control svg {
  width: 12px;
  height: 12px;
}
.control:disabled {
  opacity: 0.6;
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
.error {
  color: #a8422d;
}
.parse-time {
  display: block;
  color: var(--muted);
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
