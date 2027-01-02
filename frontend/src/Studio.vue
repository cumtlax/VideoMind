<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { Film, Link2, Menu, RotateCw, X } from 'lucide-vue-next'
import {
  api,
  type AskContext,
  type AskTarget,
  type Step,
  type StoredMessage,
  type Usage,
  type Video,
} from './api'
import { ask, listen } from './events'
import { submission } from './composer'
import Activity from './Activity.vue'
import MessageActions from './MessageActions.vue'
import MarkdownText from './MarkdownText.vue'
import ChatComposer from './ChatComposer.vue'
import LearningPane from './visualization/LearningPane.vue'
import VisualizationCard from './visualization/VisualizationCard.vue'
import type { DemoTrace, LearningArtifact, LearningNote, VisualizationCommand, VisualizationDetail } from './visualization/types'
import { canAutoApply, sameStep } from './visualization/command'
import { applyReply, conversationRows, progressText, updatePending } from './turns'

const props = defineProps<{ cid: string; title?: string }>()
const emit = defineEmits([
  'expired',
  'ready',
  'toggle-history',
  'logout',
  'learning',
])

const steps = ref<Step[]>([])
const liveUsage = ref<Usage | null>(null)
const videos = ref<Video[]>([])
const messages = ref<StoredMessage[]>([])
const selected = ref('')
const draft = ref('')
const attachment = ref<File>()
const error = ref('')
const switching = ref(false)
const loaded = ref(false)
const videosLoaded = ref(false)
const ready = ref(false)
const asking = ref('')
const askedAt = ref('')
const more = ref(false)
const submittedId = ref('')
const activeTab = ref<'video' | 'demo' | 'note'>('video')
const activeTrace = ref<VisualizationDetail | null>(null)
const traceMeta = ref<LearningArtifact | null>(null)
const activeNote = ref<LearningNote | null>(null)
const expanded = ref(false)
const mobileView = ref<'learning' | 'chat'>('learning')
const SIDE_KEY = 'videomind.side_width'
const SIDE_MIN = 300
const SIDE_CHAT_MIN = 380
const SIDE_SAVED_MAX = 4000
const sideWidth = ref(
  (() => {
    const saved = Number(localStorage.getItem(SIDE_KEY))
    if (Number.isFinite(saved) && saved >= SIDE_MIN && saved <= SIDE_SAVED_MAX) return saved
    return Math.min(480, Math.max(340, Math.round(window.innerWidth * 0.3)))
  })(),
)
const sideMax = ref(760)
function persistSideWidth() {
  localStorage.setItem(SIDE_KEY, String(sideWidth.value))
}
function maxSideWidth() {
  const narrow = window.matchMedia('(max-width: 1050px)').matches
  // 收起时 aside 仍在 DOM 中并左移出视口，用右边界估算实际占用宽度。
  const asideRight = document.querySelector('aside')?.getBoundingClientRect().right ?? 0
  const asideWidth = narrow ? 0 : Math.max(0, asideRight)
  return Math.max(SIDE_MIN, Math.floor(window.innerWidth - asideWidth - SIDE_CHAT_MIN))
}
function resizeSide(next: number) {
  const max = maxSideWidth()
  sideMax.value = max
  sideWidth.value = Math.round(Math.min(max, Math.max(SIDE_MIN, next)))
}
function startResize(e: PointerEvent) {
  if (expanded.value) return
  const startX = e.clientX
  const startWidth = sideWidth.value
  document.body.classList.add('resizing-panels')
  const move = (ev: PointerEvent) => resizeSide(startWidth + (startX - ev.clientX))
  const up = () => {
    window.removeEventListener('pointermove', move)
    window.removeEventListener('pointerup', up)
    document.body.classList.remove('resizing-panels')
    persistSideWidth()
  }
  window.addEventListener('pointermove', move)
  window.addEventListener('pointerup', up)
  e.preventDefault()
}
function nudgeSide(delta: number) {
  resizeSide(sideWidth.value + delta)
  persistSideWidth()
}
const pendingReference = ref<{ method: number; step: number; event: string; description: string; visualizationId: string; example?: string } | null>(null)
const pendingCommand = ref<VisualizationCommand | null>(null)
const appliedCommands = new Set<string>()
const artifactStore = new Map<
  string,
  { trace: VisualizationDetail | null; meta: LearningArtifact | null; note: LearningNote | null }
>()
function stashArtifacts(videoId = selected.value) {
  if (!videoId) return
  artifactStore.set(videoId, {
    trace: activeTrace.value,
    meta: traceMeta.value,
    note: activeNote.value,
  })
}
const pane = ref<InstanceType<typeof LearningPane>>()
const composer = ref<InstanceType<typeof ChatComposer>>()
const feed = ref<HTMLElement>()

let historyVersion = 0
let videoVersion = 0
let depth = 100
let viewEpoch = 0
let loadId = 0
const dismissed = ref<AskContext>()
watch([activeTab, selected, activeTrace], () => {
  viewEpoch++
  loadId++
  dismissed.value = undefined
  pendingReference.value = null
  pendingCommand.value = null
}, { flush: 'sync' })
const controller = new AbortController()
const stopped = () => controller.signal.aborted

const active = computed(() => videos.value.find((v) => v.id === selected.value))
const rows = computed(() => conversationRows(messages.value, videos.value))
const submittedVideo = computed(() => videos.value.find((v) => v.id === submittedId.value))
const showWelcome = computed(() => loaded.value && !rows.value.length && !videos.value.length && !asking.value)
function markReady() {
  if (loaded.value && videosLoaded.value && !ready.value) {
    ready.value = true
    emit('ready')
  }
}

function fail(e: unknown) {
  if (stopped()) return
  if ((e as { status?: number }).status === 401) emit('expired')
  else
    error.value =
      e instanceof TypeError
        ? '连接中断，请检查网络后重试。'
        : e instanceof Error
          ? e.message
          : '操作失败，请重试'
}

function bottom() {
  nextTick(() => {
    if (feed.value) feed.value.scrollTop = feed.value.scrollHeight
  })
}

async function history(older = false) {
  const version = ++historyVersion
  const atEnd =
    !feed.value || feed.value.scrollTop + feed.value.clientHeight >= feed.value.scrollHeight - 60
  const old = feed.value?.scrollHeight || 0
  if (older) depth += 100
  const list: StoredMessage[] = []
  for (let offset = 0; offset < depth; offset += 100) {
    const page = await api.messages(props.cid, offset)
    if (stopped() || version !== historyVersion) return
    list.unshift(...page)
    if (page.length < 100) break
  }
  more.value = list.length === depth
  messages.value = list
  void restoreArtifacts(selected.value)
  if (older)
    nextTick(() => {
      if (feed.value) feed.value.scrollTop += feed.value.scrollHeight - old
    })
  else if (atEnd) bottom()
}

async function refreshVideos() {
  const version = ++videoVersion
  const list = await api.videos(props.cid)
  if (version !== videoVersion || stopped()) return
  videos.value = list
  const current = list.find((v) => v.current) || list.at(-1)
  if (!switching.value) selected.value = current?.id ?? ''
  videosLoaded.value = true
  if (list.length) emit('learning')
  markReady()
  void restoreArtifacts(selected.value)
}

function refresh(video = true) {
  if (stopped()) return
  if (!asking.value)
    void history()
      .then(() => {
        if (!stopped()) {
          loaded.value = true
          markReady()
        }
      })
      .catch(fail)
  if (video) void refreshVideos().catch(fail)
}

// 上传、服务端刷新和手动切换共用同一条路径，在渲染新视频前替换旧资料。
watch(selected, (id, previous) => {
  stashArtifacts(previous)
  const saved = artifactStore.get(id)
  activeTrace.value = saved?.trace ?? null
  traceMeta.value = saved?.meta ?? null
  activeNote.value = saved?.note ?? null
  activeTab.value = 'video'
  expanded.value = false
  retryTurn = undefined
}, { flush: 'sync' })

function artifactEntries() {
  return messages.value.flatMap(row => (row.learning_artifacts ?? []).map(ref => ({
    ...ref, video_id: ref.video_id ?? row.video_id ?? null,
  })))
}

const restoring = new Set<string>()
async function restoreArtifacts(videoId: string) {
  if (!videoId || restoring.has(videoId)) return
  const entries = artifactEntries().reverse().filter(item => item.video_id === videoId)
  const visual = entries.find(item => item.type === 'visualization')
  const note = entries.find(item => item.type === 'note')
  if ((!visual || activeTrace.value) && (!note || activeNote.value)) return
  restoring.add(videoId)
  try {
    if (visual && !activeTrace.value) {
      const detail = await api.visualization(visual.id)
      if (stopped() || selected.value !== videoId) return
      if (!activeTrace.value) {
        activeTrace.value = detail
        traceMeta.value = visual
        stashArtifacts()
      }
    }
    if (note && !activeNote.value) {
      const detail = await api.note(note.id)
      if (stopped() || selected.value !== videoId) return
      if (!activeNote.value) {
        activeNote.value = detail
        stashArtifacts()
      }
    }
  } catch {
    // 读取失败的卡片仍可在对话中点击重试。
  } finally {
    restoring.delete(videoId)
  }
}

async function choose(id: string, restore = true) {
  if (selected.value === id) return true
  if (switching.value || !videos.value.some(v => v.id === id)) return false
  switching.value = true
  const previous = selected.value
  try {
    await api.select(props.cid, id)
    if (stopped() || selected.value !== previous) return false
    videoVersion++
    selected.value = id
    if (restore) void restoreArtifacts(id)
    return true
  } catch (e) {
    fail(e)
    return false
  } finally {
    switching.value = false
  }
}

function fill(text: string) {
  draft.value = text
  nextTick(() => composer.value?.focus())
}

const running = ref(false)
async function onRerun(example?: string) {
  const meta = traceMeta.value
  if (!meta || running.value) return
  const load = ++loadId
  running.value = true
  try {
    const detail = await api.visualization(meta.id, example)
    if (load !== loadId || stopped()) return
    activeTrace.value = detail
    stashArtifacts()
    error.value = ''
  } catch (e) {
    if (load === loadId) fail(e)
  } finally {
    running.value = false
  }
}

function onAskStep(payload: { method: number; step: number; event: string; description: string; trace: DemoTrace }) {
  const meta = traceMeta.value
  if (!meta || !activeTrace.value) return
  mobileView.value = 'chat'
  expanded.value = false
  dismissed.value = undefined
  pendingReference.value = {
    step: payload.step, method: payload.method,
    event: payload.event,
    description: payload.description,
    visualizationId: meta.id,
    example: activeTrace.value.example ?? undefined,
  }
  nextTick(() => composer.value?.focus())
}

async function openOriginal(video: Video | undefined, ms?: number) {
  if (!video) return
  const tab = window.open('about:blank', '_blank')
  try {
    const { external } = await api.play(props.cid, video.id)
    let url = external || api.streamUrl(props.cid, video.id)
    if (external && typeof ms === 'number' && ms >= 0) {
      url += (url.includes('?') ? '&' : '?') + 't=' + Math.max(0, Math.floor(ms / 1000))
    }
    if (tab) tab.location.href = url
    else window.open(url, '_blank', 'noopener,noreferrer')
  } catch (e) {
    tab?.close()
    fail(e)
  }
}

function onSeek(ms?: number) {
  void openOriginal(active.value, ms)
}

function openVideo(video: Video) {
  void openOriginal(video)
}

async function openArtifact(artifact: LearningArtifact, example?: string | null) {
  const load = ++loadId
  try {
    const note = artifact.type === 'note' ? await api.note(artifact.id) : null
    const trace = artifact.type === 'visualization' ? await api.visualization(artifact.id, example) : null
    if (stopped() || load !== loadId) return
    const refs = note?.references ?? trace?.source_refs
    const owner = artifact.video_id || artifactEntries().find(a => a.id === artifact.id)?.video_id
      || (Array.isArray(refs) && refs.find(r => typeof r?.video_id === 'string')?.video_id)
    if (owner && owner !== selected.value && !(await choose(owner, false))) return
    if (stopped() || (owner && owner !== selected.value)) return
    if (note) {
      activeNote.value = note
      activeTab.value = 'note'
    } else if (trace) {
      activeTrace.value = trace
      traceMeta.value = artifact
      activeTab.value = 'demo'
    }
    stashArtifacts()
    mobileView.value = 'learning'
    void restoreArtifacts(selected.value)
  } catch (e) {
    fail(e)
  }
}

function pausedContext(): AskContext | undefined {
  const frame = pane.value?.snapshot()
  const meta = traceMeta.value
  if (activeTab.value !== 'demo' || !meta || !frame || frame.playing) return
  return { visualization_id: meta.id, example: activeTrace.value?.example ?? undefined, step: frame.step, method: frame.method }
}

const implicitReference = computed(() => {
  const paused = pausedContext()
  return sameStep(paused, dismissed.value) ? undefined : paused
})

function clearReference() {
  dismissed.value = pausedContext()
  pendingReference.value = null
}

async function applyCommand(command: VisualizationCommand) {
  if (appliedCommands.has(command.command_id)) return
  appliedCommands.add(command.command_id)
  pendingCommand.value = null
  try {
    const current = activeTrace.value
    if (
      !current ||
      current.visualization_id !== command.visualization_id ||
      (current.example ?? null) !== (command.example ?? null)
    ) {
      await openArtifact({ type: 'visualization', id: command.visualization_id }, command.example)
      if (traceMeta.value?.id !== command.visualization_id || (activeTrace.value?.example ?? null) !== (command.example ?? null)) return
    }
    expanded.value = false
    activeTab.value = 'demo'
    await nextTick()
    pane.value?.locate(command.step, command.method)
  } catch (e) {
    fail(e)
  }
}

function onOpenReference(reference: Record<string, unknown>) {
  if (reference.type === 'visualization' && typeof reference.visualization_id === 'string') {
    const example = typeof reference.example === 'string' ? reference.example : null
    const id = reference.visualization_id
    const step = reference.step
    void openArtifact({ type: 'visualization', id }, example).then(async () => {
      await nextTick()
      if (typeof step === 'number' && traceMeta.value?.id === id && (activeTrace.value?.example ?? null) === example)
        pane.value?.locate(step, Number(reference.method || 0))
    })
    return
  }
  if (reference.type === 'video' && typeof reference.start_ms === 'number') {
    onSeek(reference.start_ms)
  }
}

let retryTurn: { question: string; trace: string; target: AskTarget; context?: AskContext } | undefined
const pendingProblem = ref<number>()
async function selectProblem(index: number, method?: number) {
  const trace = activeTrace.value
  const group = trace?.spec.problems
  if (!trace || asking.value || running.value || pendingProblem.value != null) return
  pendingProblem.value = method == null ? index : -method - 1
  try {
    if (method != null) {
      const name = trace.spec.pending_methods?.[method]
      if (name) await send({ visualization_id: trace.visualization_id, index, method }, name)
      return
    }
    if (!group || group.index === index) return
    const id = group.ids[index]
    if (id) {
      await openArtifact({ type: 'visualization', id, video_id: selected.value, title: group.items[index].title })
    } else {
      await send({ visualization_id: trace.visualization_id, index }, group.items[index].title)
    }
  } finally {
    pendingProblem.value = undefined
  }
}

async function send(problem?: AskTarget['problem'], title = '') {
  const text = problem?.method != null ? `请沿用原片案例，补生成「${title}」。` : problem ? `请用视频里的案例演示「${title}」，包含视频中这道题的所有解法。` : draft.value.trim()
  const file = problem ? undefined : attachment.value
  if ((!text && !file) || asking.value || switching.value) return
  error.value = ''
  let request
  try {
    request = problem ? { question: text, source: undefined } : submission(text, file)
  } catch (e) {
    fail(e)
    return
  }
  const { source, question } = request
  if (!problem) mobileView.value = 'chat'
  const reference = pendingReference.value
  const paused = implicitReference.value
  const context: AskContext | undefined = source || problem ? undefined : reference
    ? { visualization_id: reference.visualizationId, example: reference.example, step: reference.step, method: reference.method }
    : paused
  const previous =
    !problem && !source && retryTurn?.question === question &&
    retryTurn.target.video_id === (selected.value || undefined) && sameStep(retryTurn.context, context)
      ? retryTurn
      : undefined
  retryTurn = undefined
  const target: AskTarget = previous?.target ?? { video_id: selected.value || undefined, problem }
  const traceId = previous?.trace ??
    Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, '0')).join('')
  const sequenceAtSend = pane.value?.snapshot?.().interactionSeq ?? 0
  const retried = !!previous
  if (!problem) {
    draft.value = ''
    attachment.value = undefined
    pendingReference.value = null
  }
  liveUsage.value = null
  steps.value = question ? [{ stage: file ? 'uploading' : source ? 'submitting' : 'sending' }] : []
  askedAt.value = new Date().toISOString()
  asking.value = file ? [file.name, question].filter(Boolean).join('\n') : text
  bottom()
  let submitted = false
  let epochAtSend = viewEpoch
  try {
    if (source) {
      const record = await api.add(props.cid, source, traceId)
      submitted = true
      if (stopped()) return
      videoVersion++
      selected.value = record.video_id
      epochAtSend = viewEpoch
      if (!question) {
        historyVersion++
        messages.value.push({
          id: 'upload-' + traceId,
          turn_id: null,
          trace_id: traceId,
          role: 'USER',
          status: 'COMPLETED',
          upload: file ? 'LOCAL' : 'ONLINE',
          content: file?.name || String(source),
          upload_status: record.status,
          task_ids: [record.task_id],
          evidence: [],
          tools: [],
          steps: [],
          created_at: new Date().toISOString(),
        })
        return
      }
      target.video_id = record.video_id
      target.submitted_task_id = record.task_id
      submittedId.value = record.video_id
      void refreshVideos().catch(fail)
      steps.value.push({ stage: 'sending' })
    }
    const reply = await ask(
      props.cid,
      question,
      controller.signal,
      traceId,
      target,
      (step) => {
        if (stopped()) return
        const atEnd =
          !feed.value || feed.value.scrollTop + feed.value.clientHeight >= feed.value.scrollHeight - 60
        if (steps.value.at(-1)?.stage === step.stage && step.stage !== 'tool') steps.value.pop()
        steps.value.push(step)
        if (atEnd) bottom()
      },
      context,
    )
    if (stopped()) return
    historyVersion++
    messages.value = applyReply(
      messages.value,
      reply,
      question,
      traceId,
      steps.value,
      target.submitted_task_id,
      file
        ? { kind: 'LOCAL', name: file.name }
        : typeof source === 'string'
          ? { kind: 'ONLINE', name: source }
          : undefined,
      askedAt.value,
    )
    liveUsage.value = reply.usage
    const artifacts = reply.learning_artifacts || []
    if (problem && !artifacts.length && epochAtSend === viewEpoch) mobileView.value = 'chat'
    if (artifacts.length && epochAtSend === viewEpoch && !retried) {
      const artifact = artifacts.find((item) => item.type === 'visualization') ?? artifacts[0]
      const supplement = problem?.method != null && artifact.id === problem.visualization_id
      await openArtifact(artifact, supplement ? activeTrace.value?.example : undefined)
      if (supplement && activeTrace.value?.visualization_id === artifact.id) {
        pane.value?.locate(0, activeTrace.value.alternatives?.length ?? 0)
      }
    }
    const command = reply.visualization_command
    if (command) {
      const decision = canAutoApply(command, {
        retried,
        epochAtSend,
        epochNow: viewEpoch,
        activeId: traceMeta.value?.id ?? null,
        activeExample: activeTrace.value?.example,
        sequenceAtSend,
        sequenceNow: pane.value?.snapshot?.().interactionSeq ?? 0,
        applied: [...appliedCommands],
      })
      if (decision.ok) await applyCommand(command)
      else pendingCommand.value = command
    }
  } catch (e) {
    if (!problem && (!source || submitted) && !stopped())
      retryTurn = { question, trace: traceId, target, context }
    if (!problem && !draft.value) draft.value = submitted ? question : text
    if (!problem && !submitted) attachment.value = file
    fail(e)
  } finally {
    if (!stopped()) {
      asking.value = ''
      submittedId.value = ''
      refresh()
      bottom()
    }
  }
}

function onComposerError(message: string) {
  error.value = message
}

onMounted(() => {
  refresh()
  resizeSide(sideWidth.value)
  window.addEventListener('resize', onWindowResize)
  void listen(
    props.cid,
    controller.signal,
    refresh,
    () => emit('expired'),
    (data) => {
      const video = videos.value.find((v) => v.id === data.video_id && v.task_id === data.task_id)
      if (!video || (data.status === 'READY' && video.status !== 'READY')) {
        void refreshVideos().catch(fail)
        return
      }
      video.status = data.status
      video.current_stage = data.current_stage
      if (data.error !== undefined) video.error_message = data.error
    },
    (event) => {
      const atEnd =
        !feed.value || feed.value.scrollTop + feed.value.clientHeight >= feed.value.scrollHeight - 60
      if (!updatePending(messages.value, event)) return false
      if (event.answer !== null || event.status === 'FAILED') historyVersion++
      if (event.learning_artifacts?.length) void restoreArtifacts(selected.value)
      if (atEnd) bottom()
      return true
    },
  )
})

watch(
  () => videos.value.length,
  (count) => {
    if (!count) mobileView.value = 'chat'
  },
)

watch(
  () => rows.value.length,
  () => {
    if (asking.value) bottom()
  },
)

function onWindowResize() {
  resizeSide(sideWidth.value)
}

onBeforeUnmount(() => {
  window.removeEventListener('resize', onWindowResize)
  controller.abort()
})
</script>

<template>
  <div class="studio-shell">
    <header class="topbar">
      <button type="button" class="icon-btn" aria-label="打开会话列表" title="会话列表" @click="emit('toggle-history')">
        <Menu />
      </button>
      <strong class="top-title">{{ title || 'VideoMind' }}</strong>
    </header>

    <div v-if="showWelcome" class="welcome-stage">
      <span class="logo"></span>
      <h2>今天想学习哪段视频？</h2>
      <p class="lead">粘贴 B 站单视频链接，或上传本地视频，然后在同一条消息里提问。</p>
      <ChatComposer
        ref="composer"
        class="welcome-composer"
        v-model:draft="draft"
        v-model:attachment="attachment"
        :busy="!!asking || switching"
        @send="send"
        @error="onComposerError"
      />
      <div class="quick-prompts">
        <button type="button" @click="fill('请概括这个视频的重点内容')">概括视频</button>
        <button type="button" @click="fill('请整理这个视频的学习笔记')">生成笔记</button>
        <button type="button" @click="fill('请用视频里的例子做一个动态演示')">动态演示</button>
      </div>
      <p v-if="error" role="alert" class="composer-error">{{ error }}</p>
    </div>

    <div
      v-else
      class="studio-body"
      :class="['mobile-' + mobileView, { expanded }]"
      :style="{ '--side-width': sideWidth + 'px' }"
    >
      <div class="mobile-switch" role="tablist" aria-label="切换学习与对话">
        <button type="button" :class="{ active: mobileView === 'learning' }" @click="mobileView = 'learning'">学习</button>
        <button type="button" :class="{ active: mobileView === 'chat' }" @click="mobileView = 'chat'">对话</button>
      </div>
      <section v-show="!expanded" class="chat" aria-label="AI 学习助手">
        <header class="chat-head">
          <span>AI 学习助手</span>
          <small v-if="asking">正在回答…</small>
        </header>
        <div class="feed" ref="feed" tabindex="-1" role="log" aria-label="会话消息">
          <button v-if="more" @click="history(true).catch(fail)">查看更早的消息</button>
          <div v-if="loaded && !rows.length && !asking" class="chat-empty">
            <p>在下方输入你的问题，或把视频拖到输入框。</p>
          </div>
          <article v-for="m in rows" :key="m.id" :class="{ mine: m.role === 'USER' }">
            <MarkdownText
              v-if="m.role === 'ASSISTANT' && m.status === 'COMPLETED'"
              :source="m.content"
              :summary="m.tools?.some((t) => t.action === 'summary')"
            />
            <div v-else-if="m.attachment" class="bubble">
              <a
                v-if="m.attachment.kind === 'ONLINE' && /^https?:\/\//i.test(m.attachment.name)"
                class="sent-video"
                :href="m.attachment.name"
                target="_blank"
                rel="noopener noreferrer"
              >
                <Link2 aria-hidden="true" /><span>{{ m.attachment.name }}</span>
              </a>
              <span v-else class="sent-video"><Film aria-hidden="true" /><span>{{ m.attachment.name }}</span></span>
              <div v-if="m.content">{{ m.content }}</div>
            </div>
            <div v-else class="bubble">{{ m.content }}</div>
            <template v-if="m.role === 'ASSISTANT' && m.status === 'COMPLETED'">
              <VisualizationCard
                v-for="artifact in (m.learning_artifacts || []).filter((item) => item.type === 'visualization')"
                :key="artifact.id"
                :artifact="artifact"
                :active="traceMeta?.id === artifact.id"
                @open="openArtifact(artifact)"
              />
              <div
                v-for="artifact in (m.learning_artifacts || []).filter((item) => item.type === 'note')"
                :key="artifact.id"
                class="note-card"
              >
                <strong>{{ artifact.title || '学习笔记' }}</strong>
                <button type="button" @click="openArtifact(artifact)">打开笔记</button>
              </div>
            </template>
            <MessageActions
              v-if="m.role === 'USER' || (m.status === 'COMPLETED' && m.content)"
              :sent-at="m.created_at"
              :text="[m.attachment?.name, m.content].filter(Boolean).join('\n')"
              :label="m.role === 'USER' ? '复制提问' : '复制回复'"
            />
            <Activity
              v-if="m.role === 'ASSISTANT' && (m.steps?.length || m.tools?.length || m.usage)"
              :key="m.status"
              :steps="m.steps"
              :usage="m.usage"
              :tools="m.tools"
              :live="m.status === 'RUNNING'"
            />
          </article>
          <template v-if="asking">
            <article class="mine">
              <div class="bubble">{{ asking }}</div>
              <MessageActions :sent-at="askedAt" :text="asking" label="复制提问" />
            </article>
            <article>
              <div class="bubble" v-if="submittedId">
                {{ submittedVideo ? progressText(submittedVideo) : '已提交视频，正在获取解析进度。' }}
              </div>
              <Activity v-if="steps.length" live :steps="steps" :usage="liveUsage" />
              <div v-else class="bubble" role="status">正在提交视频…</div>
            </article>
          </template>
        </div>
        <div v-if="error" class="chat-error" role="alert">
          {{ error }}<button aria-label="关闭" @click="error = ''"><X /></button
          ><button title="重新加载" @click="refresh()"><RotateCw /></button>
        </div>
        <div v-if="pendingCommand" class="command-bar" role="status">
          <span>定位指令：第 {{ pendingCommand.step }} 步<template v-if="pendingCommand.event">（{{ pendingCommand.event }}）</template></span>
          <button type="button" @click="applyCommand(pendingCommand)">定位</button>
          <button type="button" aria-label="忽略定位指令" @click="pendingCommand = null">忽略</button>
        </div>
        <div v-if="pendingReference" class="reference">
          <span>
            引用：方案 {{ pendingReference.method + 1 }} · 第 {{ pendingReference.step }} 步<template v-if="pendingReference.step === 0">（初始状态）</template>
            · {{ pendingReference.description }}
          </span>
          <button type="button" aria-label="取消引用" title="取消引用" @click="clearReference"><X /></button>
        </div>
        <div v-else-if="implicitReference && !attachment" class="reference">
          <span>引用：方案 {{ (implicitReference.method ?? 0) + 1 }} · 第 {{ implicitReference.step }} 步 · 当前暂停位置</span>
          <button type="button" aria-label="取消引用" @click="clearReference"><X /></button>
        </div>
        <ChatComposer
          ref="composer"
          v-model:draft="draft"
          v-model:attachment="attachment"
          :busy="!!asking || switching"
          @send="send"
          @error="onComposerError"
        />
      </section>

      <div
        v-if="!expanded"
        class="pane-resizer"
        role="separator"
        aria-orientation="vertical"
        aria-label="拖动调整左右区域宽度"
        tabindex="0"
        :aria-valuenow="sideWidth"
        :aria-valuemin="300"
        :aria-valuemax="sideMax"
        @pointerdown="startResize"
        @keydown.left.prevent="nudgeSide(20)"
        @keydown.right.prevent="nudgeSide(-20)"
      ></div>

      <LearningPane
        ref="pane"
        class="learning-column"
        :cid="cid"
        :videos="videos"
        :video="active"
        :tab="activeTab"
        :busy="running || pendingProblem != null"
        :asking="!!asking"
        :pending-problem="pendingProblem"
        @problem-select="selectProblem"
        :trace="activeTrace"
        :trace-meta="traceMeta"
        :note="activeNote"
        :expanded="expanded"
        :can-generate-demo="!!active"
        :can-generate-note="!!active"
        @update:tab="activeTab = $event"
        @select-video="choose"
        @open-video="openVideo"
        @changed="refreshVideos().catch(fail)"
        @problem="error = $event"
        @rerun="onRerun"
        @ask-step="onAskStep"
        @seek="onSeek"
        @expand="expanded = !expanded"
        @suggest="fill"
        @open-reference="onOpenReference"
      />
    </div>
  </div>
</template>
