<script setup lang="ts">
import { computed, nextTick, onMounted, onBeforeUnmount, ref } from 'vue'
import {
  ArrowUp,
  FileText,
  Plus,
  Download,
  X,
  Expand,
  Film,
  Link2,
  RotateCw,
} from 'lucide-vue-next'
import { api, type StoredMessage, type Video, type Step, type Usage } from './api'
import { ask, listen } from './events'
import { submission } from './composer'
import Activity from './Activity.vue'
import MarkdownText from './MarkdownText.vue'
import VisualizationPlayer from './VisualizationPlayer.vue'
import { conversationRows, progressText } from './turns'
import VideoProgress from './VideoProgress.vue'

const steps = ref<Step[]>([])
const liveUsage = ref<Usage | null>(null)
const { cid } = defineProps<{ cid: string }>()
const emit = defineEmits(['expired'])
const videos = ref<Video[]>([]),
  messages = ref<StoredMessage[]>([])
const selected = ref(''),
  draft = ref(''),
  attachment = ref<File>(),
  dragging = ref(false)
const error = ref(''),
  busy = ref(''),
  asking = ref(''),
  more = ref(false)
const picker = ref<HTMLInputElement>(),
  input = ref<HTMLTextAreaElement>()
const preview = ref<HTMLDialogElement>(),
  feed = ref<HTMLElement>(),
  panel = ref<HTMLElement>()
const controller = new AbortController()
const active = computed(() => videos.value.find((v) => v.id === selected.value))
const files = computed(() =>
  messages.value.flatMap((m) => m.files.map((name) => ({ name, turn: m.turn_id! }))).reverse(),
)
const output = ref({ name: '', text: '' })
const rows = computed(() => conversationRows(messages.value, videos.value))
const submittedId = ref('')
const submittedVideo = computed(() => videos.value.find((v) => v.id === submittedId.value))
let historyVersion = 0,
  videoVersion = 0,
  depth = 100
const stopped = () => controller.signal.aborted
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
function clock(ms: number) {
  const n = Math.max(0, Math.floor(ms / 1000))
  return [Math.floor(n / 3600), Math.floor(n / 60) % 60, n % 60]
    .slice(n >= 3600 ? 0 : 1)
    .map((t) => String(t).padStart(2, '0'))
    .join(':')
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
    const page = await api.messages(cid, offset)
    if (stopped() || version !== historyVersion) return
    list.unshift(...page)
    if (page.length < 100) break
  }
  more.value = list.length === depth
  messages.value = list
  if (older)
    nextTick(() => {
      if (feed.value) feed.value.scrollTop += feed.value.scrollHeight - old
    })
  else if (atEnd) bottom()
}
async function refreshVideos() {
  const version = ++videoVersion
  const list = await api.videos(cid)
  if (version !== videoVersion || stopped()) return
  videos.value = list
  const current = list.find((v) => v.current) || list.at(-1)
  if (!busy.value) selected.value = current?.id ?? ''
}
function retry() {
  error.value = ''
  refresh()
}
function refresh(video = true) {
  if (stopped()) return
  if (!asking.value) void history().catch(fail)
  if (video) void refreshVideos().catch(fail)
}
async function choose(id: string) {
  if (busy.value || asking.value || selected.value === id) return
  busy.value = '切换视频'
  try {
    await api.select(cid, id)
    if (!stopped()) selected.value = id
  } catch (e) {
    fail(e)
  } finally {
    busy.value = ''
  }
}
function attach(files: FileList | null) {
  dragging.value = false
  if (!files?.length || asking.value || busy.value) return
  if (files.length !== 1 || attachment.value) {
    error.value = '一次只能添加一个视频，请先发送或移除已有附件。'
    return
  }
  if (!/\.(mp4|mkv|webm|avi|mov|m4v|mts|ts)$/i.test(files[0].name)) {
    error.value = '请选择视频文件，如 MP4、MOV 或 WebM。'
    return
  }
  error.value = ''
  attachment.value = files[0]
  input.value?.focus()
}
function picked() {
  if (!picker.value) return
  attach(picker.value.files)
  picker.value.value = ''
}
function drag(event: DragEvent) {
  if (!event.dataTransfer?.types.includes('Files')) return
  event.preventDefault()
  dragging.value = !asking.value && !busy.value
}
function leave(event: DragEvent) {
  if (
    event.relatedTarget instanceof Node &&
    (event.currentTarget as HTMLElement).contains(event.relatedTarget)
  )
    return
  dragging.value = false
}
function drop(event: DragEvent) {
  if (!event.dataTransfer?.files.length) return
  event.preventDefault()
  attach(event.dataTransfer.files)
}
async function send() {
  const text = draft.value.trim()
  const file = attachment.value
  if ((!text && !file) || asking.value || busy.value) return
  error.value = ''
  let request
  try {
    request = submission(text, file)
  } catch (e) {
    fail(e)
    return
  }
  const { source, question } = request
  const traceId = Array.from(crypto.getRandomValues(new Uint8Array(16)), b =>
    b.toString(16).padStart(2, '0'),
  ).join('')
  draft.value = ''
  attachment.value = undefined
  liveUsage.value = null
  steps.value = question ? [{ stage: file ? 'uploading' : source ? 'submitting' : 'sending' }] : []
  asking.value = file ? [file.name, question].filter(Boolean).join('\n') : text
  bottom()
  let submitted = false
  try {
    if (source) {
      const record = await api.add(cid, source, traceId)
      submitted = true
      if (stopped()) return
      if (!question) return
      submittedId.value = record.video_id
      void refreshVideos().catch(fail)
      steps.value.push({ stage: 'sending' })
    }
    const reply = await ask(cid, question, controller.signal, traceId, (step) => {
      if (stopped()) return
      const atEnd =
        !feed.value || feed.value.scrollTop + feed.value.clientHeight >= feed.value.scrollHeight - 60
      if (steps.value.at(-1)?.stage === step.stage && step.stage !== 'tool') steps.value.pop()
      steps.value.push(step)
      if (atEnd) bottom()
    })
    liveUsage.value = reply.usage
  } catch (e) {
    if (!draft.value) draft.value = submitted ? question : text
    if (!submitted) attachment.value = file
    fail(e)
  } finally {
    if (!stopped()) {
      // 保留发送中的气泡，直到历史记录接替它，避免上传成功后短暂消失。
      const loaded = history()
      void refreshVideos().catch(fail)
      await loaded.catch(fail)
      asking.value = ''
      submittedId.value = ''
      bottom()
    }
  }
}
function key(e: KeyboardEvent) {
  if (e.isComposing || e.keyCode === 229 || e.shiftKey) return
  if (e.key === 'Enter') {
    e.preventDefault()
    if (!e.repeat) void send()
  }
}
async function view(turn: string, name: string) {
  try {
    const text = await api.file(cid, turn, name)
    if (stopped()) return
    output.value = { name, text }
    preview.value?.showModal()
  } catch (e) {
    fail(e)
  }
}
function download() {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(new Blob([output.value.text], { type: 'application/octet-stream' }))
  a.download = output.value.name
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 1000)
}
onMounted(() => {
  refresh()
  void listen(
    cid,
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
      video.completed_parts = data.completed_parts
      video.total_parts = data.total_parts
    },
  )
})
onBeforeUnmount(() => controller.abort())
</script>
<template>
  <div class="studio">
    <section class="chat">
      <div class="feed" ref="feed" tabindex="-1" role="log" aria-label="会话消息">
        <button v-if="more" @click="history(true).catch(fail)">查看更早的消息</button>
        <div v-if="!rows.length && !asking" class="welcome">
          <span class="logo"></span>
          <h2>{{ active ? '想了解视频的哪一部分？' : '今天想分析什么视频？' }}</h2>
          <p>
            {{
              active ? '在下方输入你的问题。' : '把视频拖到输入框，或者直接粘贴视频链接。'
            }}
          </p>
        </div>
        <article v-for="m in rows" :key="m.id" :class="{ mine: m.role === 'USER' }">
          <small
            >{{ m.role === 'USER' ? '你' : 'VideoMind' }} ·
            {{
              new Date(m.created_at).toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit' })
            }}</small
          >
          <MarkdownText
            v-if="m.role === 'ASSISTANT' && m.status === 'COMPLETED'"
            :source="m.content"
            :summary="m.tools?.some((t) => t.action === 'summary')"
          />
          <div v-else-if="m.attachment" class="bubble">
            <a v-if="m.attachment.kind === 'ONLINE' && /^https?:\/\//i.test(m.attachment.name)"
              class="sent-video" :href="m.attachment.name" target="_blank" rel="noopener noreferrer">
              <Link2 aria-hidden="true" /><span>{{ m.attachment.name }}</span>
            </a>
            <span v-else class="sent-video"><Film aria-hidden="true" /><span>{{ m.attachment.name }}</span></span>
            <div v-if="m.content">{{ m.content }}</div>
          </div>
          <div v-else class="bubble">{{ m.content }}</div>
          <template v-if="m.role === 'ASSISTANT' && m.status === 'COMPLETED'">
            <VisualizationPlayer
              v-for="(spec, i) in m.visualizations"
              :key="i"
              :spec="spec"
            />
          </template>
          <Activity
            v-if="m.role === 'ASSISTANT' && (m.steps?.length || m.tools?.length || m.usage)"
            :key="m.status"
            :steps="m.steps"
            :trace-id="m.trace_id"
            :usage="m.usage"
            :tools="m.tools"
            :live="m.status === 'RUNNING'"
          />
          <button v-for="name in m.files" :key="name" class="tag" @click="view(m.turn_id!, name)">
            <Expand />打开笔记
          </button>
        </article>
        <template v-if="asking">
          <article class="mine">
            <small>你</small>
            <div class="bubble">{{ asking }}</div>
          </article>
          <article>
            <small>VideoMind</small>
            <div class="bubble" v-if="submittedId">
              {{ submittedVideo ? progressText(submittedVideo) : '已提交视频，正在获取解析进度。' }}
            </div>
            <Activity v-if="steps.length" live :steps="steps" :usage="liveUsage" />
            <div v-else class="bubble" role="status">正在提交视频…</div>
          </article>
        </template>
      </div>
      <div v-if="error" role="alert">
        {{ error }}<button aria-label="关闭" @click="error = ''"><X /></button
        ><button title="重新加载" @click="retry">
          <RotateCw />
        </button>
      </div>
      <form
        class="composer"
        :class="{ dragging }"
        @submit.prevent="send()"
        @dragover="drag"
        @dragleave="leave"
        @drop="drop"
      >
        <input
          hidden
          type="file"
          ref="picker"
          accept=".mp4,.mkv,.webm,.avi,.mov,.m4v,.mts,.ts"
          @change="picked"
        />
        <div v-if="attachment" class="attachment" role="status">
          <Film /><span :title="attachment.name">{{ attachment.name }}</span>
          <button type="button" aria-label="移除视频附件" @click="attachment = undefined"><X /></button>
        </div>
        <textarea
          ref="input"
          name="content"
          :readonly="!!asking"
          v-model="draft"
          rows="2"
          aria-label="输入问题"
          maxlength="12000"
          :placeholder="attachment ? '可以附上问题，留空仅解析视频' : '输入问题、粘贴链接或拖入视频'"
          @keydown="key"
        ></textarea>
        <footer>
          <button
            type="button"
            title="添加视频附件"
            aria-label="添加视频附件"
            :disabled="!!busy || !!asking || !!attachment"
            @click="picker?.click()"
          >
            <Plus />
          </button>
          <button
            class="primary"
            aria-label="发送问题"
            :disabled="(!draft.trim() && !attachment) || !!asking || !!busy"
          >
            <ArrowUp />
          </button>
        </footer>
      </form>
    </section>
    <section ref="panel" tabindex="-1" class="resources" aria-label="会话视频">
      <h3>
        <Film />会话视频 <small>{{ videos.length }}</small>
      </h3>
      <p v-if="!videos.length">在聊天中发送视频后，可在这里查看解析进度。</p>
      <p v-if="busy" role="status">{{ busy }}…</p>
      <ul class="video-list">
        <li v-for="(v, i) in videos" :key="v.id" :class="{ current: v.id === selected }">
          <button
            class="asset"
            :aria-pressed="v.id === selected"
            :disabled="!!busy || !!asking"
            :title="v.title"
            @click="choose(v.id)"
          >
            <span>{{ i + 1 }}. {{ v.title }}</span
            ><small v-if="v.duration_ms">{{ clock(v.duration_ms) }}</small>
          </button>
          <VideoProgress :video="v" />
        </li>
      </ul>
      <h3>
        <FileText />视频笔记 <small>{{ files.length }}</small>
      </h3>
      <p v-if="!files.length">生成的 Markdown 笔记会显示在这里。</p>
      <button v-for="(f, i) in files" :key="f.name" class="asset" @click="view(f.turn, f.name)">
        <FileText /><span>视频笔记 {{ files.length - i }}</span
        ><Expand />
      </button>
    </section>
  </div>
  <dialog class="preview" ref="preview" @close="output = { name: '', text: '' }">
    <footer>
      <strong>Markdown 笔记</strong><button @click="download"><Download />下载</button
      ><button aria-label="关闭预览" @click="preview?.close()"><X /></button>
    </footer>
    <div class="note-body"><MarkdownText :source="output.text" /></div>
  </dialog>
</template>
