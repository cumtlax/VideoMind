<script setup lang="ts">
import { computed, nextTick, onMounted, onBeforeUnmount, ref } from 'vue'
import {
  ArrowUp,
  Link2,
  Upload,
  FileText,
  MonitorPlay,
  Play,
  Plus,
  Download,
  X,
  ExternalLink,
  Expand,
  Film,
  Sparkles,
  ScanEye,
  RotateCw,
} from 'lucide-vue-next'
import { api, API_BASE, type StoredMessage, type Evidence, type Video } from './api'
import { listen } from './events'

const { cid } = defineProps<{ cid: string }>()
const emit = defineEmits(['expired'])
const videos = ref<Video[]>([]),
  messages = ref<StoredMessage[]>([])
const selected = ref(''),
  src = ref(''),
  external = ref(''),
  draft = ref(''),
  url = ref('')
const error = ref(''),
  busy = ref(''),
  asking = ref(''),
  more = ref(false),
  vision = ref(false)
const player = ref<HTMLVideoElement>(),
  picker = ref<HTMLInputElement>(),
  linkDialog = ref<HTMLDialogElement>()
const preview = ref<HTMLDialogElement>(),
  feed = ref<HTMLElement>(),
  panel = ref<HTMLElement>()
const controller = new AbortController()
const active = computed(() => videos.value.find((v) => v.id === selected.value))
const stages: Record<string, string> = {
  PENDING: '排队中',
  PROCESSING: '解析中',
  PARTIAL: '部分可用',
  READY: '已就绪',
  FAILED: '解析失败',
  RETRYING: '重试中',
  CANCELLED: '已取消',
}
const files = computed(() =>
  messages.value.flatMap((m) => m.files.map((name) => ({ name, turn: m.turn_id! }))).reverse(),
)
const output = ref({ name: '', text: '' })
const note = computed(() => output.value.name.endsWith('.md'))
const prompts = [
  { label: '概括视频', icon: Sparkles, content: '请概括整个视频，提炼关键内容。' },
  {
    label: '生成笔记',
    icon: FileText,
    content: '请根据当前视频生成一份 Markdown 笔记文件，整理主题和关键要点。',
  },
  { label: '交互演示', icon: MonitorPlay, content: '请用当前视频的核心内容生成一个交互式 HTML 教学演示。' },
]
const rows = computed(() => {
  const answers = new Map(messages.value.filter((m) => m.role === 'ASSISTANT').map((m) => [m.turn_id, m]))
  const questions = new Set(messages.value.filter((m) => m.role === 'USER').map((m) => m.turn_id))
  return messages.value.flatMap((m) => {
    if (!m.turn_id) return [m]
    if (m.role === 'ASSISTANT') return questions.has(m.turn_id) ? [] : [m]
    const reply = answers.get(m.turn_id)
    return reply ? [m, reply] : [m]
  })
})
const stateText: Record<string, string> = {
  WAITING_FOR_VIDEO: '等待视频资料，完成后自动续答',
  RUNNING: '正在续答…',
  READY_TO_RUN: '即将续答',
  FAILED: '续答失败，请重新提问',
}
const seek = ref(0)
let playVersion = 0,
  historyVersion = 0,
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
  if (current && current.id !== selected.value && !busy.value) await choose(current.id, 0, false)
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
function jump() {
  if (player.value && player.value.readyState >= 1) {
    player.value.currentTime = Math.min(seek.value, player.value.duration || seek.value)
  }
}
function onlineLink(raw: string, time: number) {
  const target = new URL(raw)
  if (target.hostname === 'www.youtube.com' || target.hostname === 'www.bilibili.com')
    target.searchParams.set('t', String(Math.floor(time)))
  return target.href
}
async function choose(id: string, ms = 0, save = true) {
  const version = ++playVersion
  if (save) busy.value = '切换视频'
  try {
    if (save && id !== selected.value) await api.select(cid, id)
    const media = await api.play(cid, id)
    if (stopped() || version !== playVersion) return
    const change = selected.value !== id
    seek.value = ms / 1000
    selected.value = id
    external.value = media.external ? onlineLink(media.external, seek.value) : ''
    src.value = external.value ? '' : API_BASE + '/api/media/' + cid + '/' + id + '/stream'
    await nextTick()
    if (!change) jump()
    if (save && window.innerWidth < 900) panel.value?.scrollIntoView({ block: 'start' })
  } catch (e) {
    if (version === playVersion) fail(e)
  } finally {
    if (save) busy.value = ''
  }
}
function locate(ref: Evidence) {
  const video = videos.value.find((v) => v.id === ref.video_id)
  if (!video) return
  if (video.source_type === 'ONLINE' && video.id === selected.value && external.value) {
    window.open(onlineLink(external.value, ref.start_ms / 1000), '_blank', 'noopener,noreferrer')
  } else void choose(video.id, ref.start_ms)
}
async function add(source: string | File) {
  if (!source || busy.value) return
  busy.value = '正在提交视频'
  error.value = ''
  try {
    const record = await api.add(cid, source)
    if (stopped()) return
    linkDialog.value?.close()
    url.value = ''
    await refreshVideos()
    await choose(record.video_id, 0, false)
  } catch (e) {
    linkDialog.value?.close()
    fail(e)
  } finally {
    busy.value = ''
  }
}
function picked() {
  const file = picker.value?.files?.[0]
  if (picker.value) picker.value.value = ''
  if (file) void add(file)
}
async function send(text = draft.value.trim()) {
  if (!text || asking.value || busy.value) return
  if (/^https?:\/\/\S+$/i.test(text)) {
    await add(text)
    if (!error.value) draft.value = ''
    return
  }
  error.value = ''
  const manual = text === draft.value.trim()
  if (manual) draft.value = ''
  asking.value = text
  bottom()
  try {
    await api.ask(cid, text, vision.value)
  } catch (e) {
    if (manual && !draft.value) draft.value = text
    fail(e)
  } finally {
    if (!stopped()) {
      asking.value = ''
      await Promise.all([history(), refreshVideos()]).catch(fail)
      bottom()
    }
  }
}
function key(e: KeyboardEvent) {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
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
  void listen(cid, controller.signal, refresh, () => emit('expired'))
})
onBeforeUnmount(() => controller.abort())
</script>
<template>
  <div class="studio">
    <section class="chat">
      <div class="feed" ref="feed" role="log" aria-label="会话消息">
        <button v-if="more" @click="history(true).catch(fail)">查看更早的消息</button>
        <div v-if="!rows.length && !asking" class="welcome">
          <span class="logo"></span>
          <h2>{{ active ? '想了解视频的哪一部分？' : '今天想分析什么视频？' }}</h2>
          <p>{{ active ? '输入问题，或选择下方的操作开始。' : '添加视频，或直接在下方提问。' }}</p>
        </div>
        <article v-for="m in rows" :key="m.id" :class="{ mine: m.role === 'USER' }">
          <small
            >{{ m.role === 'USER' ? '你' : 'VideoMind' }} ·
            {{
              new Date(m.created_at).toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit' })
            }}</small
          >
          <div class="bubble">{{ m.content }}</div>
          <small v-if="stateText[m.status]">{{ stateText[m.status] }}</small>
          <details v-if="m.evidence.length">
            <summary>查看证据 · {{ m.evidence.length }}</summary>
            <button
              v-for="(e, i) in m.evidence"
              :key="i"
              class="tag"
              :disabled="!!busy || !!asking"
              @click="locate(e)"
            >
              <Play />{{ videos.find((v) => v.id === e.video_id)?.title }} · {{ clock(e.start_ms) }} –
              {{ clock(e.end_ms) }}
            </button>
          </details>
          <button v-for="name in m.files" :key="name" class="tag" @click="view(m.turn_id!, name)">
            <Expand />打开{{ name.endsWith('.md') ? '笔记' : '演示' }}
          </button>
        </article>
        <template v-if="asking"
          ><article class="mine">
            <div class="bubble">{{ asking }}</div>
          </article>
          <p class="thinking">VideoMind 正在分析…</p></template
        >
      </div>
      <div v-if="error" role="alert">
        {{ error }}<button aria-label="关闭" @click="error = ''"><X /></button
        ><button
          title="重新加载"
          @click="retry"
        >
          <RotateCw />
        </button>
      </div>
      <div class="actions" v-if="active">
        <button
          class="tag"
          v-for="a in prompts"
          :key="a.label"
          @click="send(a.content)"
          :disabled="!!busy || !!asking"
        >
          <component :is="a.icon" />{{ a.label }}
        </button>
      </div>
      <form class="composer" @submit.prevent="send()">
        <textarea
          name="content"
          v-model="draft"
          rows="2"
          aria-label="输入问题"
          maxlength="12000"
          placeholder="输入问题，Shift + Enter 换行"
          @keydown="key"
        ></textarea>
        <footer>
          <button
            type="button"
            title="上传视频"
            aria-label="上传视频"
            :disabled="!!busy || !!asking"
            @click="picker?.click()"
          >
            <Plus />
          </button>
          <button
            type="button"
            title="添加视频链接"
            aria-label="添加视频链接"
            :disabled="!!busy || !!asking"
            @click="linkDialog?.showModal()"
          >
            <Link2 />
          </button>
          <button
            type="button"
            :aria-pressed="vision"
            title="允许向视觉模型发送截图"
            @click="vision = !vision"
          >
            <ScanEye />画面分析
          </button>
          <button class="primary" aria-label="发送问题" :disabled="!draft.trim() || !!asking || !!busy">
            <ArrowUp />
          </button>
        </footer>
        <small v-if="vision">本轮允许发送截图至阿里云，可能产生费用。</small>
      </form>
    </section>
    <section ref="panel" class="resources" aria-label="视频资料">
      <h3>
        <Film />视频资料 <small>{{ videos.length }}</small>
      </h3>
      <video
        v-if="src"
        :key="src"
        :src="src"
        width="640"
        height="360"
        ref="player"
        controls
        playsinline
        preload="metadata"
        @loadedmetadata="jump"
        @error="error = '播放失败，请检查视频编码或重新登录。'"
      ></video>
      <a v-else-if="external" class="screen" :href="external" target="_blank" rel="noopener noreferrer"
        ><ExternalLink />在原站播放 · {{ clock(seek * 1000) }}</a
      >
      <div v-else class="screen"><Play />添加视频后在这里播放</div>
      <div class="actions">
        <button :disabled="!!busy || !!asking" class="tag" @click="picker?.click()">
          <Upload />本地上传
        </button>
        <button class="tag" :disabled="!!busy || !!asking" @click="linkDialog?.showModal()">
          <Link2 />粘贴链接
        </button>
      </div>
      <input
        hidden
        type="file"
        ref="picker"
        accept=".mp4,.mkv,.webm,.avi,.mov,.m4v,.mts,.ts"
        @change="picked"
      />
      <p v-if="busy" role="status">{{ busy }}…</p>
      <button
        class="asset"
        v-for="v in videos"
        :key="v.id"
        :aria-pressed="v.id === selected"
        :disabled="!!busy || !!asking"
        @click="choose(v.id)"
      >
        <Play /><span
          >{{ v.title
          }}<small
            >{{ stages[v.status] || v.status }} · {{ v.duration_ms ? clock(v.duration_ms) : '时长待探测' }}
            {{ v.total_parts ? v.completed_parts + '/' + v.total_parts + ' 段' : '' }}</small
          ></span
        >
      </button>
      <h3>
        <FileText />笔记与演示 <small>{{ files.length }}</small>
      </h3>
      <p v-if="!files.length">通过对话生成的文件会保存在这里。</p>
      <button v-for="(f, i) in files" :key="f.name" class="asset" @click="view(f.turn, f.name)">
        <FileText v-if="f.name.endsWith('.md')" /><MonitorPlay v-else /><span
          >{{ f.name.endsWith('.md') ? '视频笔记' : '交互演示' }} {{ files.length - i }}</span
        ><Expand />
      </button>
    </section>
  </div>
  <dialog ref="linkDialog">
    <form @submit.prevent="add(url.trim())">
      <h3><Link2 /><label for="url">添加视频链接</label></h3>
      <input id="url" type="url" v-model="url" required placeholder="B 站、YouTube 或抖音单视频链接" />
      <footer>
        <button type="button" @click="linkDialog?.close()">取消</button
        ><button class="primary" :disabled="!!busy">添加视频</button>
      </footer>
    </form>
  </dialog>
  <dialog class="preview" ref="preview" @close="output = { name: '', text: '' }">
    <footer>
      <strong>{{ note ? 'Markdown 笔记' : '交互演示' }}</strong
      ><button @click="download"><Download />下载</button
      ><button aria-label="关闭预览" @click="preview?.close()"><X /></button>
    </footer>
    <pre v-if="note">{{ output.text }}</pre>
    <iframe
      v-else-if="output.name"
      sandbox="allow-scripts"
      referrerpolicy="no-referrer"
      title="交互演示"
      :srcdoc="output.text"
    ></iframe>
  </dialog>
</template>
