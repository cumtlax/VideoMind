<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { ChevronLeft, ChevronRight, MessageSquareText, Pause, Play, RotateCcw, Rewind, Maximize2 } from 'lucide-vue-next'
import type { DemoTrace } from './types'
import {
  arrayCells,
  clampStep,
  inputText,
  layoutTree,
  parseDemoInput,
  pointerMarks,
  rangeCaption,
  stepLabel,
  variableRows,
  variantLabel,
} from './trace'
import ArrayView from './ArrayView.vue'
import CodeView from './CodeView.vue'
import RecursionTreeView from './RecursionTreeView.vue'
import ResultsView from './ResultsView.vue'
import StackView from './StackView.vue'
import VariableView from './VariableView.vue'

const props = withDefaults(
  defineProps<{
    trace: DemoTrace
    title?: string
    sourceLabel?: string | null
    editable?: boolean
    canSeek?: boolean
    expanded?: boolean
  }>(),
  { editable: true, canSeek: true, expanded: false },
)

const emit = defineEmits<{
  (e: 'ask-step', payload: { step: number; event: string; description: string; trace: DemoTrace }): void
  (e: 'seek'): void
  (e: 'rerun', input: { nums: number[]; target?: number }): void
  (e: 'expand'): void
  (e: 'switch-revision', revision: number): void
}>()

const index = ref(0)
const playing = ref(false)
const speed = ref(1)
const interactionSeq = ref(0)
const reduceMotion = ref(false)
const numsText = ref('')
const targetText = ref('')
const inputError = ref('')
let timer: number | undefined
let media: MediaQueryList | undefined

const lastStep = computed(() => clampStep(props.trace, props.trace.total_steps ?? props.trace.frames.length - 1))
const frame = computed(() => props.trace.frames[clampStep(props.trace, index.value)])
const nextFrame = computed(() => (index.value < lastStep.value ? props.trace.frames[index.value + 1] : null))
const isBinary = computed(() => props.trace.algorithm === 'binary_search')
const cells = computed(() => arrayCells(props.trace, index.value))
const pointers = computed(() => pointerMarks(props.trace, index.value))
const rows = computed(() => variableRows(props.trace, index.value))
const tree = computed(() => layoutTree(props.trace, index.value))
const title = computed(() => props.title || variantLabel(props.trace))
const caption = computed(() => rangeCaption(props.trace, index.value))

function syncInput() {
  const text = inputText(props.trace)
  numsText.value = text.nums
  targetText.value = text.target
  inputError.value = ''
}

function clearTimer() {
  if (timer !== undefined) {
    window.clearTimeout(timer)
    timer = undefined
  }
}

function pause() {
  clearTimer()
  playing.value = false
}

function setStep(value: number, user = false) {
  const clamped = clampStep(props.trace, value)
  if (clamped === index.value) return
  index.value = clamped
  if (user) interactionSeq.value += 1
}

function jump(value: number, user = true) {
  pause()
  setStep(value, user)
}

function schedule() {
  clearTimer()
  if (!playing.value) return
  timer = window.setTimeout(() => {
    if (!playing.value) return
    if (index.value >= lastStep.value) {
      pause()
      return
    }
    setStep(index.value + 1)
    schedule()
  }, 1500 / speed.value)
}

function toggle() {
  if (playing.value) return pause()
  if (index.value >= lastStep.value) setStep(0)
  playing.value = true
  schedule()
}

function reset() {
  jump(0)
}

function onSpeed() {
  if (playing.value) schedule()
}

function onKey(event: KeyboardEvent) {
  const target = event.target as HTMLElement | null
  if (target && target.closest('input, textarea, select, [contenteditable="true"]')) return
  if (event.altKey || event.ctrlKey || event.metaKey) return
  if (event.key === 'ArrowLeft') {
    event.preventDefault()
    jump(index.value - 1)
  } else if (event.key === 'ArrowRight') {
    event.preventDefault()
    jump(index.value + 1)
  } else if (event.key === ' ' || event.key === 'Spacebar') {
    // 焦点在按钮上时保留原生空格点击，避免重复触发。
    if (target && target.closest('button')) return
    event.preventDefault()
    toggle()
  } else if (event.key === 'Home') {
    event.preventDefault()
    jump(0)
  } else if (event.key === 'End') {
    event.preventDefault()
    jump(lastStep.value)
  }
}

function askStep() {
  pause()
  emit('ask-step', {
    step: index.value,
    event: frame.value.event,
    description: frame.value.description,
    trace: props.trace,
  })
}

function rerun() {
  const parsed = parseDemoInput(props.trace, numsText.value, targetText.value)
  if (!parsed.ok) {
    inputError.value = parsed.error
    return
  }
  inputError.value = ''
  emit('rerun', parsed.input)
}

function updateMotionPreference() {
  reduceMotion.value = !!media?.matches
}

watch(
  () => props.trace,
  () => {
    pause()
    index.value = 0
    interactionSeq.value += 1
    syncInput()
  },
)

onMounted(() => {
  syncInput()
  media = window.matchMedia?.('(prefers-reduced-motion: reduce)')
  updateMotionPreference()
  media?.addEventListener?.('change', updateMotionPreference)
})

onBeforeUnmount(() => {
  pause()
  media?.removeEventListener?.('change', updateMotionPreference)
})

defineExpose({
  locate(step: number) {
    pause()
    index.value = clampStep(props.trace, step)
    interactionSeq.value += 1
  },
  pause,
  snapshot() {
    return { step: index.value, playing: playing.value, interactionSeq: interactionSeq.value }
  },
})
</script>

<template>
  <section
    class="viz-player"
    :class="{ 'reduced-motion': reduceMotion, expanded }"
    tabindex="0"
    :aria-label="title"
    @keydown="onKey"
  >
    <header class="viz-head">
      <div class="titles">
        <h3>{{ title }}</h3>
        <div class="meta">
          <span class="tag variant">{{ trace.engine_version }} · {{ trace.code_ref }}</span>
          <span v-if="sourceLabel" class="tag source">{{ sourceLabel }}</span>
          <span class="tag">{{ index }} / {{ lastStep }} 步</span>
          <select
            v-if="(trace.revisions?.length || 0) > 1"
            class="revision"
            :value="trace.revision ?? 1"
            aria-label="演示版本"
            @change="emit('switch-revision', Number(($event.target as HTMLSelectElement).value))"
          >
            <option v-for="item in trace.revisions" :key="item.revision" :value="item.revision">
              第 {{ item.revision }} 版{{ item.source_label ? ' · ' + item.source_label : '' }}
            </option>
          </select>
        </div>
      </div>
      <div class="head-actions">
        <button type="button" class="ghost" :title="expanded ? '恢复默认宽度' : '展开演示'" @click="emit('expand')">
          <Maximize2 />{{ expanded ? '恢复' : '展开演示' }}
        </button>
      </div>
    </header>
    <form v-if="editable" class="rerun" @submit.prevent="rerun">
      <label>
        nums
        <input v-model="numsText" aria-label="数组 nums" spellcheck="false" autocomplete="off" />
      </label>
      <label v-if="isBinary">
        target
        <input v-model="targetText" aria-label="目标值 target" spellcheck="false" autocomplete="off" inputmode="numeric" />
      </label>
      <button type="submit" class="ghost">重新运行</button>
      <p v-if="inputError" role="alert">{{ inputError }}</p>
    </form>

    <div class="viz-stage">
      <template v-if="isBinary">
        <ArrayView :cells="cells" :pointers="pointers" :caption="caption" />
      </template>
      <template v-else>
        <div class="perm-grid">
          <div class="perm-main">
            <ArrayView :cells="cells" :caption="caption" />
            <ResultsView :results="trace.results" :count="frame.result_count" />
          </div>
          <RecursionTreeView :layout="tree" />
        </div>
      </template>
    </div>

    <p class="explain" aria-live="polite" aria-atomic="true">
      <strong v-if="index === 0">{{ frame.description }}</strong>
      <strong v-else>{{ stepLabel(index) }}<template v-if="frame.line_id"> · 第 {{ trace.code.lines[frame.line_id] }} 行</template>：{{ frame.description }}</strong>
      <span v-if="nextFrame" class="next">下一步预告：{{ nextFrame.description }}</span>
    </p>

    <div class="scrub">
      <input
        type="range"
        :value="index"
        min="0"
        :max="lastStep"
        step="1"
        aria-label="演示进度"
        :aria-valuetext="stepLabel(index) + '，共 ' + lastStep + ' 步'"
        @input="jump(($event.target as HTMLInputElement).valueAsNumber)"
      />
      <span class="step-count">{{ index }} / {{ lastStep }}</span>
    </div>

    <div class="controls">
      <button type="button" :disabled="index === 0" aria-label="上一步" title="上一步" @click="jump(index - 1)">
        <ChevronLeft />
      </button>
      <button type="button" class="primary" @click="toggle">
        <Pause v-if="playing" /><RotateCcw v-else-if="index === lastStep" /><Play v-else />
        {{ playing ? '暂停' : index === lastStep ? '重置重播' : '播放' }}
      </button>
      <button type="button" :disabled="index === lastStep" aria-label="下一步" title="下一步" @click="jump(index + 1)">
        <ChevronRight />
      </button>
      <button type="button" class="ghost" title="重置" @click="reset"><Rewind />重置</button>
      <select v-model.number="speed" aria-label="播放速度" @change="onSpeed">
        <option v-for="rate in [0.5, 1, 1.5, 2]" :key="rate" :value="rate">{{ rate }}×</option>
      </select>
      <button type="button" class="ghost ask" @click="askStep"><MessageSquareText />问这一步</button>
      <button v-if="canSeek" type="button" class="ghost" @click="emit('seek')">回看原片</button>
    </div>

    <div class="viz-bottom">
      <CodeView :code="trace.code" :active-line-id="frame.line_id" />
      <div class="side">
        <VariableView :rows="rows" />
        <StackView v-if="!isBinary" :stack="frame.stack" />
      </div>
    </div>
  </section>
</template>

<style scoped>
.viz-player {
  --viz-bg: #f7f8fa;
  --viz-content: #ffffff;
  --viz-ink: #1e293b;
  --viz-muted: #64748b;
  --viz-line: #e2e8f0;
  --viz-primary: #4f46e5;
  --viz-visit: #3b82f6;
  --viz-done: #10b981;
  --viz-compare: #f59e0b;
  --viz-error: #ef4444;
  --viz-excluded: #cbd5e1;
  display: flex;
  flex-direction: column;
  gap: 10px;
  min-height: 0;
  height: 100%;
  overflow: auto;
  padding: 14px;
  background: var(--viz-bg);
  color: var(--viz-ink);
  font-size: 13px;
  outline: none;
}
.viz-player > * {
  flex: none;
}
.viz-player:focus-visible {
  box-shadow: inset 0 0 0 2px var(--viz-primary);
}
.viz-head {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 10px;
  flex-wrap: wrap;
}
.titles h3 {
  font-size: 16px;
  margin: 0 0 4px;
  display: block;
}
.meta {
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
}
.tag {
  display: inline-block;
  padding: 1px 7px;
  border-radius: 999px;
  border: 1px solid var(--viz-line);
  background: #fff;
  font-size: 11px;
  color: var(--viz-muted);
}
.tag.variant {
  color: var(--viz-primary);
  border-color: #c7d2fe;
  background: #eef2ff;
}
.revision {
  border: 1px solid var(--viz-line);
  border-radius: 999px;
  padding: 1px 8px;
  font-size: 11px;
  color: var(--viz-ink);
  background: #fff;
  max-width: 220px;
}
.head-actions {
  display: flex;
  gap: 6px;
}
.rerun {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  padding: 8px 10px;
  background: #fff;
  border: 1px solid var(--viz-line);
  border-radius: 10px;
}
.rerun label {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-size: 12px;
  color: var(--viz-muted);
}
.rerun input {
  width: 165px;
  padding: 4px 7px;
  border: 1px solid var(--viz-line);
  border-radius: 6px;
  font: 12px ui-monospace, monospace;
  background: #fff;
  color: var(--viz-ink);
}
.rerun [role='alert'] {
  width: 100%;
  margin: 0;
  padding: 2px 4px;
  font-size: 12px;
}
.viz-stage {
  background: var(--viz-content);
  border: 1px solid var(--viz-line);
  border-radius: 12px;
  padding: 10px 12px 6px;
  min-height: 0;
}
.perm-grid {
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
  gap: 12px;
  align-items: start;
}
.perm-main {
  display: grid;
  gap: 8px;
  min-width: 0;
}
@media (max-width: 1180px) {
  .perm-grid {
    grid-template-columns: minmax(0, 1fr);
  }
}
.explain {
  margin: 0;
  padding: 8px 11px;
  background: #fff;
  border-left: 3px solid var(--viz-primary);
  border-radius: 0 8px 8px 0;
  font-size: 13px;
  line-height: 1.6;
}
.explain strong {
  display: block;
  font-weight: 600;
}
.explain .next {
  display: block;
  margin-top: 3px;
  color: var(--viz-muted);
  font-size: 12px;
}
.scrub {
  display: flex;
  align-items: center;
  gap: 8px;
}
.scrub input[type='range'] {
  flex: 1;
  padding: 0;
  margin: 0;
  border: 0;
  background: none;
  accent-color: var(--viz-primary);
  cursor: pointer;
}
.step-count {
  font-variant-numeric: tabular-nums;
  font-size: 12px;
  color: var(--viz-muted);
  min-width: 64px;
  text-align: right;
}
.controls {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
}
.controls button,
.controls select,
.ghost {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 6px 9px;
  border: 1px solid var(--viz-line);
  border-radius: 8px;
  background: #fff;
  color: var(--viz-ink);
  font-size: 12px;
  cursor: pointer;
}
.controls button:disabled {
  opacity: 0.5;
}
.controls button:hover,
.ghost:hover {
  background: #f1f5f9;
}
.controls .primary {
  background: var(--viz-primary);
  border-color: var(--viz-primary);
  color: #fff;
  min-width: 88px;
  justify-content: center;
}
.controls .primary:hover {
  background: #4338ca;
}
.controls .ask {
  margin-left: auto;
  border-color: #c7d2fe;
  color: var(--viz-primary);
  background: #eef2ff;
}
.controls svg,
.ghost svg {
  width: 14px;
  height: 14px;
}
.viz-bottom {
  display: grid;
  grid-template-columns: minmax(0, 1.15fr) minmax(0, 1fr);
  gap: 10px;
  align-items: start;
  margin-top: 2px;
}
.side {
  display: grid;
  gap: 8px;
  min-width: 0;
}
@media (max-width: 1000px) {
  .viz-bottom {
    grid-template-columns: minmax(0, 1fr);
  }
}
.reduced-motion :deep(*) {
  transition: none !important;
  animation: none !important;
}
</style>
