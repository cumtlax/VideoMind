<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { ChevronDown, LoaderCircle, Wrench, Check, Circle, CircleAlert, Clock3 } from 'lucide-vue-next'
import type { Step, Tool, Usage } from './api'

type Panel = 'steps' | 'usage'

const props = defineProps<{
  steps?: Step[]
  tools?: Tool[]
  usage?: Usage | null
  live?: boolean
}>()
const elapsed = ref(0)
let timer: number | undefined
onMounted(() => {
  if (!props.live) return
  const start = performance.now()
  timer = window.setInterval(() => {
    elapsed.value = Math.floor((performance.now() - start) / 1000)
  }, 1000)
})
onBeforeUnmount(() => window.clearInterval(timer))
const labels: Record<string, string> = {
  uploading: '正在上传视频',
  submitting: '正在提交视频链接',
  sending: '正在发送问题',
  context: '正在读取会话上下文',
  analyze: '正在分析问题',
  respond: '正在整理工具返回的资料',
  write_reply: '正在生成回答',
  verify: '正在核对回答与视频证据',
  partial_verified: '已保留核实通过的部分',
  answer_retry: '正在检查未通过的回答',
  check_reply: '正在检查回答',
  merge: '正在合并分段摘要',
  summary: '正在概括视频',
  search_video: '正在检索视频资料',
  get_video_content: '正在读取指定片段',
  get_frames: '正在提取并分析画面',
  list:'正在列出会话视频', switch:'正在切换视频', status:'正在查询视频进度',
  duration: '正在核对视频时长',
  load_video: '正在查询或切换视频',
  create_output: '正在生成内容',
  create_visualization: '正在生成动态演示',
}
function label(s: Step) {
  const name = s.action || s.tool || s.stage
  if (s.stage === 'subtask' && s.item) return '正在处理第 ' + s.item + ' 项'
  const item = s.item ? '第 ' + s.item + ' 项 · ' : ''
  const batch = s.total && s.total > 1 ? ' · 第 ' + s.batch + ' / ' + s.total + ' 批' : ''
  return item + (labels[name] || '正在处理') + batch
}
// 默认展开执行记录；三个面板互斥，点开一个会关闭其它已打开的。
const open = ref<Panel | null>('steps')
function toggle(panel: Panel) {
  open.value = open.value === panel ? null : panel
}
const timeline = computed<Step[]>(() => {
  if (!props.steps?.length) return (props.tools ?? []).map((t) => ({ ...t, stage: 'tool' }))
  const finished = new Map(props.steps.filter((s) => s.stage === 'tool_end').map((s) => [s.call_id, s]))
  return props.steps
    .filter((s) => s.stage !== 'tool_end' && s.stage !== 'sending')
    .map((s) => (s.stage === 'tool' ? finished.get(s.call_id) ?? s : s))
})
const count = computed(() => timeline.value.filter((s) => s.tool).length)
const current = computed(() => props.steps?.at(-1))
const states: Record<string, string> = { failed: '失败', waiting: '等待视频', done: '完成' }
function sampleTime(ms: number) {
  const seconds = Math.floor(ms / 1000)
  const stamp = [Math.floor(seconds / 60), seconds % 60].map((n) => String(n).padStart(2, '0')).join(':')
  return stamp + (ms % 1000 ? '.' + String(ms % 1000).padStart(3, '0') : '')
}
function duration(ms: number) {
  return ms < 1000 ? Math.round(ms) + ' ms' : (ms / 1000).toFixed(1) + ' 秒'
}
function running(s: Step) {
  return props.live && !s.status && (s.tool || s === current.value)
}
</script>

<template>
  <section class="activity" :class="{ past: !live }">
    <div v-if="live && current" class="now">
      <LoaderCircle aria-hidden="true" class="spinning" />
      <span role="status">{{ current.stage === 'tool_end' ? current.reason || states[current.status!] : label(current) }}</span>
      <span class="time">{{ elapsed }} 秒</span>
    </div>
    <div class="activity-tabs" role="tablist" aria-label="回答详情">
      <button
        type="button"
        class="activity-tab"
        role="tab"
        :aria-expanded="open === 'steps'"
        :aria-selected="open === 'steps'"
        @click="toggle('steps')"
      >
        <Wrench />执行记录<span v-if="count"> · 已调用 {{ count }} 次工具</span>
        <ChevronDown class="caret" :class="{ open: open === 'steps' }" />
      </button>
      <button
        type="button"
        class="activity-tab"
        role="tab"
        :aria-expanded="open === 'usage'"
        :aria-selected="open === 'usage'"
        @click="toggle('usage')"
      >
        用量详情
        <ChevronDown class="caret" :class="{ open: open === 'usage' }" />
      </button>
    </div>
    <div v-if="open === 'steps'" class="activity-panel" role="tabpanel" aria-label="执行记录">
      <ol v-if="timeline.length">
        <li
          v-for="(s, i) in timeline"
          :key="s.call_id ?? i"
          :class="{ active: running(s), failed: s.status === 'failed' }"
        >
          <LoaderCircle v-if="running(s)" class="spinning" />
          <CircleAlert v-else-if="s.status === 'failed'" />
          <Clock3 v-else-if="s.status === 'waiting'" />
          <Check v-else-if="s.status === 'done'" />
          <Circle v-else />
          <span>{{ label(s).replace(/^正在/, '') }}</span>
          <code v-if="s.tool">{{ s.tool }}</code>
          <span v-if="running(s)">进行中</span>
          <span v-else-if="s.status">{{ states[s.status] }}</span>
          <span v-if="s.reason">{{ s.reason }}</span>
          <span v-if="s.sampled_ms?.length">采样 {{ s.sampled_ms.map(sampleTime).join('、') }}</span>
          <span v-if="s.frames_left != null">剩余 {{ s.frames_left }} 帧</span>
          <span v-if="s.count && s.status === 'done'">获取 {{ s.count }} 条资料</span>
          <span v-if="s.duration_ms != null" class="duration">{{ duration(s.duration_ms) }}</span>
        </li>
      </ol>
      <p v-else class="empty">暂无执行记录。</p>
    </div>
    <div v-if="open === 'usage'" class="activity-panel" role="tabpanel" aria-label="用量详情">
      <dl v-if="props.usage" class="usage-details">
        <div><dt>输入 Token</dt><dd>{{ props.usage.input_tokens.toLocaleString() }}</dd></div>
        <div><dt>输出 Token</dt><dd>{{ props.usage.output_tokens.toLocaleString() }}</dd></div>
        <div><dt>总 Token</dt><dd>{{ props.usage.total_tokens.toLocaleString() }}</dd></div>
        <div><dt>模型调用</dt><dd>{{ props.usage.calls }} 次</dd></div>
        <div><dt>耗时</dt><dd>{{ duration(props.usage.duration_ms) }}</dd></div>
      </dl>
      <p v-else class="empty">暂无用量信息。</p>
    </div>
  </section>
</template>

<style scoped>
.activity {
  flex: none;
  color: var(--main);
  margin: 0 0 18px;
  font-size: 14px;
}
.now,
.activity-tabs,
li {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
.now {
  padding: 5px 0;
  font-weight: 600;
}
.time {
  color: var(--muted);
  font-weight: 400;
  font-size: 12px;
  font-variant-numeric: tabular-nums;
}
.activity-tabs {
  gap: 16px;
  margin: 2px 0 0;
}
.activity-tab {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 4px 0;
  border: 0;
  border-radius: 0;
  background: none;
  color: var(--muted);
  font-size: 13px;
  line-height: 1.4;
}
.activity-tab svg {
  width: 14px;
  height: 14px;
}
.activity-tab .caret {
  width: 13px;
  height: 13px;
  transition: transform 0.2s ease;
}
.activity-tab .caret.open {
  transform: rotate(180deg);
}
.activity-tab:hover {
  background: none;
  color: var(--main);
}
.activity-tab[aria-expanded='true'] {
  background: none;
  border: 0;
  color: var(--main);
  font-weight: 600;
}
.activity-panel {
  margin: 8px 0 0 4px;
}
.activity-panel ol {
  display: grid;
  gap: 7px;
  margin: 0;
  padding: 5px 10px;
  border-left: 1px solid var(--line);
  list-style: none;
}
.activity-panel li {
  font-size: 13px;
  color: var(--muted);
}
li svg {
  width: 12px;
  height: 12px;
  color: var(--main);
}
.active {
  color: var(--main);
  font-weight: 600;
}
.failed,
.failed svg {
  color: #a8422d;
}
.duration {
  margin-left: auto;
  font-variant-numeric: tabular-nums;
}
code {
  padding: 1px 5px;
  border-radius: 5px;
  background: var(--wash);
  font-size: 12px;
  overflow-wrap: anywhere;
}
.usage-details {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 4px 18px;
  margin: 0;
  padding: 7px 10px;
  border-left: 1px solid var(--line);
  font-size: 12px;
}
.usage-details div {
  display: flex;
  justify-content: space-between;
  gap: 10px;
}
.usage-details dt {
  color: var(--muted);
}
.usage-details dd {
  margin: 0;
  font-variant-numeric: tabular-nums;
  color: var(--main);
}
.empty {
  margin: 0;
  padding: 4px 2px;
  color: var(--muted);
  font-size: 12px;
}
@media (prefers-reduced-motion: no-preference) {
  .spinning {
    animation: spin 1.2s linear infinite;
  }
}
@keyframes spin {
  to {
    transform: rotate(360deg);
  }
}
</style>
