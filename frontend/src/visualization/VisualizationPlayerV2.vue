<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { ChevronLeft, ChevronRight, MessageSquareText, Pause, Play, RotateCcw, Maximize2, Minimize2, History, Video } from 'lucide-vue-next'
import type { DemoTrace } from './types'
import { approachPoints, clampStep, stepLabel, variableRows } from './trace'
import { sceneDocument } from './scene'
import AutoScene from './AutoScene.vue'
import CodeView from './CodeView.vue'
import GraphScene from './GraphScene.vue'

const props = withDefaults(
  defineProps<{
    trace: DemoTrace
    title?: string
    busy?: boolean
    canSeek?: boolean
    expanded?: boolean
  }>(),
  { busy: false, canSeek: true, expanded: false },
)

const emit = defineEmits<{
  (e: 'ask-step', payload: { method: number; step: number; event: string; description: string; trace: DemoTrace }): void
  (e: 'seek', ms?: number): void
  (e: 'rerun', example?: string): void
  (e: 'expand'): void
}>()

const index = ref(0)
const playing = ref(false)
const speed = ref(1)
const interactionSeq = ref(0)
const example = ref('')
const method = ref(0)
const navRef = ref<HTMLElement>()
const methods = computed(() => [props.trace, ...(props.trace.alternatives ?? [])])
const trace = computed(() => methods.value[method.value] || props.trace)
const spec = computed(() => trace.value.spec)
const points = computed(() => {
  const { stages, summary, approach } = spec.value
  if (stages?.length) return stages
  return approachPoints(summary || approach || '').map(detail => ({ title: '', detail, lines: [] as number[] }))
})
const automatic = computed(() => ['array', 'bars', 'grid'].includes(trace.value.variant))
const isGraph = computed(() => trace.value.variant === 'graph')
const stamp = (ms: number) => [Math.floor(ms / 60000), Math.floor(ms / 1000) % 60].map(n => String(n).padStart(2,'0')).join(':')
function selectMethod(i: number) {
  if (!methods.value[i]) return
  pause()
  method.value = i
  index.value = 0
  interactionSeq.value++
}
function moveMethod(delta: number) {
  const count = methods.value.length
  if (count < 2) return
  selectMethod((method.value + delta + count) % count)
  nextTick(() => navRef.value?.querySelector<HTMLElement>('button[aria-pressed="true"]')?.focus())
}
let timer: number | undefined

const lastStep = computed(() => clampStep(trace.value, trace.value.total_steps ?? trace.value.frames.length - 1))
const frame = computed(() => trace.value.frames[clampStep(trace.value, index.value)])
const scene = computed(() => sceneDocument(frame.value.svg || ''))
const currentLine = computed(() => frame.value.line_id ? trace.value.code.lines[frame.value.line_id] : 0)
const idea = ref<HTMLElement>()
watch([currentLine, () => props.expanded, trace], () => {
  const panel = idea.value
  if (!props.expanded || !panel || panel.scrollHeight <= panel.clientHeight) return
  const item = panel.querySelector<HTMLElement>('[aria-current="step"]')
  if (!item) { panel.scrollTop = 0; return }
  const top = item.offsetTop - panel.scrollTop
  const heading = panel.querySelector<HTMLElement>('.idea-heading')?.offsetHeight ?? 0
  if (top < heading || top + item.offsetHeight > panel.clientHeight)
    panel.scrollTop = item.offsetTop - (panel.clientHeight + heading - item.offsetHeight) / 2
}, { flush: 'post' })
const rows = computed(() => variableRows(trace.value, index.value))
const title = computed(() => props.title || trace.value.algorithm)
const stack = computed(() => frame.value?.stack ?? [])
const stackItems = computed(() => stack.value.slice(-6).reverse())
const hiddenStack = computed(() => Math.max(0, (frame.value.stack_depth ?? stack.value.length) - stackItems.value.length))

function syncInput() {
  example.value = String(props.trace.spec.input.example ?? '')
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
  const clamped = clampStep(trace.value, value)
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
  if (!lastStep.value) return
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
    method: method.value, step: index.value,
    event: frame.value.event,
    description: frame.value.description,
    trace: trace.value,
  })
}

function rerun() {
  if (example.value.trim() && !props.busy) {
    pause()
    emit('rerun', example.value.trim())
  }
}

const workspaceEl = ref<HTMLElement>()
const splitRight = ref<number | null>(null)
const SPLIT_KEY = 'videomind.viz_right_width'
const SPLIT_MIN = 300
const SPLIT_LEFT_MIN = 360
const SPLIT_GAP = 17
const splitMax = computed(() => {
  const width = workspaceEl.value?.clientWidth ?? 0
  return width ? Math.max(SPLIT_MIN, Math.round(width - SPLIT_LEFT_MIN - SPLIT_GAP)) : 0
})
const splitStyle = computed(() => (splitRight.value == null ? {} : { '--viz-right': `${splitRight.value}px` }))
function setSplit(value: number): number {
  const width = workspaceEl.value?.clientWidth ?? 0
  const max = width ? Math.max(SPLIT_MIN, width - SPLIT_LEFT_MIN - SPLIT_GAP) : Math.max(SPLIT_MIN, value)
  splitRight.value = Math.round(Math.min(max, Math.max(SPLIT_MIN, value)))
  return splitRight.value
}
function splitCurrent() {
  if (splitRight.value != null) return splitRight.value
  return Math.round(workspaceEl.value?.querySelector<HTMLElement>('.viz-bottom')?.getBoundingClientRect().width ?? 400)
}
function startSplit(e: PointerEvent) {
  if (!props.expanded || !workspaceEl.value) return
  const startX = e.clientX
  const startWidth = splitCurrent()
  document.body.classList.add('resizing-split')
  const move = (ev: PointerEvent) => setSplit(startWidth + (startX - ev.clientX))
  const up = () => {
    window.removeEventListener('pointermove', move)
    window.removeEventListener('pointerup', up)
    document.body.classList.remove('resizing-split')
    if (splitRight.value != null) localStorage.setItem(SPLIT_KEY, String(splitRight.value))
  }
  window.addEventListener('pointermove', move)
  window.addEventListener('pointerup', up)
  e.preventDefault()
}
function nudgeSplit(delta: number) {
  setSplit(splitCurrent() + delta)
  if (splitRight.value != null) localStorage.setItem(SPLIT_KEY, String(splitRight.value))
}

watch(() => props.trace, (next, old) => {
  selectMethod(next.visualization_id === old.visualization_id && methods.value[method.value] ? method.value : 0)
  syncInput()
})
onMounted(() => {
  syncInput()
  const saved = Number(localStorage.getItem(SPLIT_KEY))
  if (Number.isFinite(saved) && saved >= SPLIT_MIN && saved <= 4000) splitRight.value = saved
})
onBeforeUnmount(pause)

defineExpose({
  locate(step: number, selected = method.value) {
    selectMethod(selected)
    index.value = clampStep(trace.value, step)
  },
  pause,
  snapshot() {
    return { method: method.value, step: index.value, playing: playing.value, interactionSeq: interactionSeq.value }
  },
})
</script>

<template>
  <section class="viz-player" tabindex="0" :aria-label="title" @keydown="onKey">
    <header class="viz-head">
      <h3>{{ title }}</h3>
      <button class="head-actions" @click="emit('expand')"><Minimize2 v-if="expanded" /><Maximize2 v-else />{{ expanded ? '恢复' : '展开' }}</button>
    </header>
    <div ref="workspaceEl" class="workspace" :class="{ expanded }" :style="splitStyle">
      <div class="playback">
        <div v-if="methods.length > 1" ref="navRef" class="methods" role="group" aria-label="选择解法"
          @keydown.left.stop.prevent="moveMethod(-1)" @keydown.right.stop.prevent="moveMethod(1)">
          <button v-for="(m, i) in methods" :key="i" :aria-pressed="method === i" :title="m.spec.name" @click="selectMethod(i)">
            <small>方案 {{ i + 1 }}</small><span>{{ m.spec.name }}</span>
          </button>
        </div>
        <form class="rerun" @submit.prevent="rerun">
          <label for="demo-input">测试用例</label>
          <textarea id="demo-input" v-model="example" rows="1" maxlength="4096" spellcheck="false"
            :disabled="busy" @keydown.enter.exact.prevent="rerun" />
          <button class="primary" :disabled="busy || !example.trim()">{{ busy ? '运行中…' : '运行' }}</button>
          <button class="restore" type="button" :disabled="busy || (props.trace.example == null && example === props.trace.spec.input.example)"
            @click="pause(); emit('rerun')"><History />恢复视频案例</button>
        </form>
        <small v-if="example !== props.trace.spec.input.example">当前仍显示上次运行结果，点击运行后更新。</small>
        <div v-if="lastStep" class="controls">
          <button class="reset" title="重置" aria-label="重置" @click="reset"><RotateCcw /><span>重置</span></button>
          <div class="transport">
            <button :disabled="!index" aria-label="上一步" @click="jump(index - 1)"><ChevronLeft />上一步</button>
            <button class="primary" @click="toggle">
              <Pause v-if="playing"/><RotateCcw v-else-if="index === lastStep"/><Play v-else/>
              {{ playing ? '暂停' : index === lastStep ? '重播' : '播放' }}
            </button>
            <button :disabled="index === lastStep" aria-label="下一步" @click="jump(index + 1)">下一步<ChevronRight /></button>
          </div>
          <select v-model.number="speed" aria-label="播放速度" @change="onSpeed">
            <option v-for="rate in [0.5, 1, 1.5, 2]" :key="rate" :value="rate">{{ rate }}×</option>
          </select>
          <label class="scrub">
            <input type="range" min="0" :max="lastStep" :value="index" aria-label="演示进度"
              @input="jump(($event.target as HTMLInputElement).valueAsNumber)" />
            <span>{{ index }} / {{ lastStep }}</span>
          </label>
        </div>
        <div class="explain" aria-live="polite">
          <b>{{ stepLabel(index) }}</b><strong>{{ frame.description }}</strong>
          <code v-for="r in rows.filter(r => r.after.length < 36).slice(0, 4)" :key="r.name">{{ r.name }} = {{ r.after }}</code>
        </div>
        <div class="viz-stage" :class="{ 'with-side': stackItems.length > 0 }">
          <article class="panel" :class="{ sequence: trace.variant === 'array' }">
            <GraphScene v-if="isGraph && frame.graph" :key="`${method}:${trace.spec.input.example}`" :graph="frame.graph" :step="frame.index" />
            <p v-else-if="isGraph" role="alert">当前步骤缺少图形数据，请重新生成演示。</p>
            <AutoScene v-else-if="automatic && (frame.values?.length || !frame.rows?.length)" :frame="frame" :layout="trace.variant" :columns="trace.spec.columns" />
            <template v-else-if="frame.svg">
              <iframe v-if="scene" loading="lazy" sandbox="" referrerpolicy="no-referrer" class="scene"
                :srcdoc="scene" :title="frame.description" tabindex="-1" />
              <p v-else role="alert">画面未通过安全检查。</p>
            </template>
            <div v-for="(row, j) in frame.rows" :key="j" class="view-row">
              <small>{{ row.label }}</small><AutoScene :frame="row" layout="array" />
            </div>
            <small v-if="frame.hidden_rows">另有 {{ frame.hidden_rows }} 行辅助数据未展开</small>
          </article>
          <section v-if="stackItems.length" class="stack-panel" aria-label="调用栈">
            <small>调用栈 · 顶部为当前调用</small>
            <TransitionGroup name="call" tag="ol">
              <li v-for="(item, k) in stackItems" :key="item.id" :class="{ top: k === 0 }">
                <code>{{ item.call }}</code>
                <span v-if="item.status">{{ item.status }}</span>
              </li>
            </TransitionGroup>
            <small v-if="hiddenStack">栈底还有 {{ hiddenStack }} 层调用</small>
          </section>
        </div>
        <div class="actions">
          <strong v-if="index === lastStep">结果 · {{ trace.result }}</strong>
          <button class="ask" @click="askStep"><MessageSquareText />问这一步</button>
          <button v-if="canSeek" @click="emit('seek', trace.code.start_ms ?? undefined)">
            <Video />
            {{ trace.code.start_ms != null ? '回看代码 ' + stamp(trace.code.start_ms) : '回看原片' }}
          </button>
        </div>
      </div>
      <div
        v-if="expanded"
        class="viz-splitter"
        role="separator"
        aria-orientation="vertical"
        aria-label="拖动调整演示区与代码区宽度"
        tabindex="0"
        :aria-valuenow="splitRight ?? undefined"
        :aria-valuemin="300"
        :aria-valuemax="splitMax || undefined"
        @pointerdown="startSplit"
        @keydown.left.prevent="nudgeSplit(20)"
        @keydown.right.prevent="nudgeSplit(-20)"
      ></div>
      <div class="viz-bottom">
        <section v-if="points.length" ref="idea" class="approach">
          <div class="idea-heading">
            <h4>{{ spec.name || '解题思路' }}</h4>
            <small v-if="spec.origin">{{ spec.origin === '视频' ? '视频思路' : spec.origin }}</small>
          </div>
          <p v-if="spec.stages?.length && spec.summary">{{ spec.summary }}</p>
          <ol>
            <li v-for="(point, i) in points" :key="i" :aria-current="point.lines.includes(currentLine) ? 'step' : undefined">
              <strong v-if="point.title">{{ point.title }}</strong>
              <template v-for="(part, j) in point.detail.split(/(`[^`]+`)/)" :key="j"><code v-if="j % 2">{{ part.slice(1, -1) }}</code><template v-else>{{ part }}</template></template>
            </li>
          </ol>
          <footer v-if="spec.time || spec.space">
            <span v-if="spec.time">时间 <code>{{ spec.time }}</code></span>
            <span v-if="spec.space">空间 <code>{{ spec.space }}</code></span>
          </footer>
        </section>
        <CodeView v-if="trace.code.text" :step="index" :code="trace.code" :active-line-id="frame.line_id" />
      </div>
    </div>
  </section>
</template>

<style scoped>
.viz-player { --viz-line:#dbe3ef; --viz-muted:#65748b; --viz-primary:#086bda; color:#142943; font:14px/1.55 system-ui,sans-serif; display:grid; padding:14px clamp(10px, 2vw, 20px) 18px; gap:16px; min-width:0; grid-template-columns:minmax(0,1fr); container:player / inline-size; outline-offset:3px }
.viz-player * { box-sizing:border-box }
.workspace,.playback { display:grid; grid-template-columns:minmax(0,1fr); gap:16px; align-content:start }
.playback { container-type:inline-size }
@container player (min-width:860px) {
  .workspace.expanded { grid-template-columns:minmax(0,1fr) 17px clamp(300px, var(--viz-right, 40%), calc(100% - 377px)); column-gap:0; align-items:start }
  .workspace.expanded > .viz-splitter { display:block }
  .expanded .viz-bottom { grid-template-columns:minmax(0,1fr); position:sticky; top:8px }
  .expanded .viz-bottom > .code { grid-row:1 }
  .expanded .viz-bottom :deep(section.code .code-scroll) { max-height:clamp(150px,28dvh,360px) }
  .expanded .viz-bottom .approach { padding-top:0; position:relative; overflow:auto; max-height:clamp(190px,28dvh,420px) }
  .expanded .idea-heading { position:sticky; top:0; z-index:1; background:white; margin:0 -14px; padding:10px 14px; border-bottom:1px solid var(--viz-line) }
  .expanded .explain strong { flex-basis:calc(100% - 110px) }
}
header,.actions,.explain { display:flex; align-items:center; flex-wrap:wrap; gap:8px }
h3,h4,p { margin:0 }
h3 { flex:1; font-size:17px; line-height:1.4; min-width:0; overflow-wrap:anywhere }
h4 { margin:8px 0; font-size:19px }
button,select,.panel,.viz-bottom>* { border:1px solid var(--viz-line); border-radius:10px; background:white; color:inherit }
button,select { display:inline-flex; align-items:center; gap:5px; padding:6px 12px; font:inherit; font-size:13px; min-height:34px; justify-content:center; cursor:pointer }
button:hover:not(:disabled),button[aria-pressed=true] { border-color:#398ff0; background:#e5f2ff; color:#00519f }
button:disabled { opacity:.45; cursor:default }
button.primary { background:#0969ce; color:white; border-color:transparent }
button.primary:hover:not(:disabled) { background:#0759b1; color:white }
button svg { width:15px; height:15px }
.methods { display:grid; grid-auto-flow:column; grid-auto-columns:minmax(0,1fr); gap:6px }
.methods button { min-width:0; justify-content:center; font-size:13px; padding:7px 6px }
.methods small { white-space:nowrap }
.methods span { overflow:hidden; white-space:nowrap; text-overflow:ellipsis }
@container (max-width:620px) { .methods button { flex-direction:column; gap:1px } .methods span { max-width:100% } }
small,.scrub { font:12px/1.45 system-ui; color:#526985 }
.rerun { display:grid; grid-template-columns:auto minmax(0,1fr) auto auto; align-items:center; gap:10px; background:#f5f8fc; padding:10px 12px; border-radius:12px }
.rerun label { color:#526985; font-size:13px }
textarea { width:100%; min-width:0; padding:7px 10px; font:14px/20px monospace; background:white; border:1px solid var(--viz-line); border-radius:8px; resize:vertical; color:inherit }
.rerun .primary { min-height:36px; background:#e1efff; color:#075ab4; border-color:#bdd9f8; padding-inline:16px }
.restore,.reset,.head-actions,.actions button { background:transparent; color:#405d7d; border-color:transparent; padding:5px 7px }
.controls { display:grid; grid-template-columns:1fr auto 1fr; align-items:center; gap:8px 12px }
.reset { justify-self:start }
.controls select { justify-self:end; min-width:72px }
.transport { display:flex; gap:10px }
.transport button { min-width:86px; min-height:38px }
.scrub { grid-column:1/-1; display:flex; align-items:center; gap:14px; font-variant-numeric:tabular-nums }
.scrub span { min-width:5ch; text-align:right; white-space:nowrap }
.scrub input { flex:1; min-width:0; margin:0; accent-color:#0969ce; cursor:pointer }
.explain b,.approach small,.stack-panel small { border-radius:20px; padding:4px 10px; color:#075fbd; background:#e3f1ff; white-space:nowrap }
.explain b { font-size:13px; padding:3px 9px }
.explain strong { flex:1; min-width:160px; font-size:14px }
.explain code { font:12px/1.5 monospace; padding:4px 8px; border-radius:6px; background:#edf4fe; overflow-wrap:anywhere; max-width:100% }
.explain code { border-left:3px solid #1479db }
.viz-stage { display:grid; grid-template-columns:minmax(0,1fr); gap:12px; align-items:start }
.panel { padding:18px; background:radial-gradient(ellipse at center,#e8f3ff,#f9fcff 90%); border-radius:17px; min-height:155px; display:flex; flex-direction:column; justify-content:center; gap:10px; overflow:hidden; min-width:0 }
.panel.sequence { padding:14px; gap:7px; min-height:130px }
.stack-panel { display:grid; grid-template-columns:minmax(0,1fr); gap:8px; min-width:0; padding:12px; border:1px solid var(--viz-line); border-radius:16px; background:#f8fafc }
.stack-panel small { font-size:13px; white-space:normal }
.stack-panel ol { list-style:none; margin:0; padding:0; display:grid; grid-template-columns:minmax(0,1fr); grid-auto-rows:1fr; gap:6px; max-height:280px; overflow:auto }
.stack-panel li { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:2px 8px; padding:8px 9px; font:500 13px/20px system-ui,sans-serif; overflow-wrap:anywhere; border-radius:8px; background:#f4f8fd; border:1px solid #dfe9f4; min-width:0 }
.stack-panel li.top { background:#e3f1ff; border-color:#8cc2f7 }
.stack-panel code { font:inherit; color:#173a5e }
.stack-panel li.top code { color:#064a96 }
.stack-panel li span { color:#526985 }
.scene { border:0; width:100%; aspect-ratio:2.1; max-height:52vh; min-height:150px }
.actions { justify-content:flex-end; gap:12px; margin-top:-6px }
.actions .ask { color:#075ab4; background:#eff6ff }
.actions strong { margin-right:auto; color:#077652 }
.viz-splitter { display:none; position:relative; align-self:stretch; cursor:col-resize; touch-action:none; outline:none }
.viz-splitter::before { content:''; position:absolute; top:0; bottom:0; left:50%; width:1px; transform:translateX(-50%); background:var(--viz-line); transition:background-color .15s ease, width .15s ease }
.viz-splitter:hover::before,.viz-splitter:focus-visible::before,body.resizing-split .viz-splitter::before { width:3px; background:#8fc7b3 }
.viz-bottom { display:grid; gap:12px; grid-template-columns:minmax(0,2fr) minmax(0,3fr) }
.viz-bottom>* { padding:14px; min-width:0; border-radius:16px; overflow-wrap:anywhere }
.viz-bottom>:only-child { grid-column:1/-1 }
.approach { font-size:14px; line-height:1.5; color:#425a76; align-self:start }
.idea-heading,.approach footer { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:6px }
.idea-heading h4 { font-size:18px; color:#142943; margin:0 }
.idea-heading small { font-size:12px; padding:2px 8px }
.approach p { margin:8px 0 0 }
.approach ol { list-style:none; counter-reset:phase; margin:10px -6px 0; padding:0 }
.approach li { position:relative; padding:4px 6px 4px 33px; border-radius:9px; counter-increment:phase }
.approach li::before { content:counter(phase); position:absolute; left:6px; top:5px; width:19px; border-radius:50%; text-align:center; background:#eaf2fc; color:#0864ba; font:600 12px/19px system-ui }
.approach li[aria-current] { background:#eaf4ff; color:#124f92 }
.approach li[aria-current]::before { background:#086bda; color:white }
.approach strong { display:block; color:#173454 }
.approach code { display:inline-block; max-width:100%; font:13px/1.5 ui-monospace,Consolas,monospace; background:#edf2f8; border-radius:4px; padding:1px 3px; white-space:normal }
.approach footer { border-top:1px solid var(--viz-line); padding-top:10px; margin-top:10px; font-size:13px }
.approach footer code { color:#142943; font-weight:600; background:none }
@container (min-width:680px) { .viz-stage.with-side { grid-template-columns:minmax(0,1fr) minmax(180px,30%) } }
@container (max-width:620px) { .viz-bottom { grid-template-columns:minmax(0,1fr) } .panel { padding:12px } button,select { font-size:13px; padding:6px 8px } }
@container (max-width:560px) {
  .rerun { grid-template-columns:minmax(0,1fr) auto auto; gap:8px }
  .restore { grid-row:1; grid-column:2/-1; justify-self:end }
  .rerun textarea { grid-column:1/3; grid-row:2 }
  .rerun .primary { grid-column:3; grid-row:2 }
  .transport { gap:6px }
  .transport button { min-width:0 }
  .reset span { display:none }
}
@container (max-width:390px) {
  .rerun textarea { grid-column:1/-1 }
  .rerun .primary { grid-column:1/-1; grid-row:3 }
  .controls { grid-template-columns:auto 1fr auto; gap:6px }
  .transport { grid-column:1/-1; grid-row:1; justify-content:center }
  .transport button { flex:1; padding-inline:3px }
  .scrub { grid-column:2; grid-row:2; gap:6px }
  .controls select { grid-column:3; grid-row:2; min-width:0 }
  .actions { gap:4px }
}
:global(body.resizing-split) { cursor:col-resize; user-select:none }
@media (prefers-reduced-motion: no-preference) {
  .stack-panel ol { position:relative }
  .call-move, .call-enter-active, .call-leave-active { transition: transform .2s ease, opacity .2s ease }
  .call-enter-from, .call-leave-to { opacity:0; transform: translateY(-12px) }
  .call-leave-active { position:absolute; width:100%; pointer-events:none }
}
</style>
