<script setup lang="ts">
import { computed, nextTick, ref, watch } from 'vue'
import {
  ChevronDown,
  ChevronUp,
  Download,
  ExternalLink,
  FileText,
  Film,
  Lightbulb,
  Plus,
  Sparkles,
} from 'lucide-vue-next'
import type { Video } from '../api'
import type { DemoTrace, LearningArtifact, LearningNote } from './types'
import VisualizationPlayerV2 from './VisualizationPlayerV2.vue'
import VideoProgress from '../VideoProgress.vue'
import MarkdownText from '../MarkdownText.vue'

const props = defineProps<{
  cid: string
  videos: Video[]
  video?: Video
  tab: 'video' | 'demo' | 'note'
  busy?: boolean
  pendingProblem?: number
  asking?: boolean
  trace?: DemoTrace | null
  traceMeta?: LearningArtifact | null
  note?: LearningNote | null
  expanded?: boolean
  canGenerateDemo?: boolean
  canGenerateNote?: boolean
}>()
const emit = defineEmits<{
  (e: 'update:tab', tab: 'video' | 'demo' | 'note'): void
  (e: 'select-video', id: string): void
  (e: 'open-video', video: Video): void
  (e: 'changed'): void
  (e: 'problem', message: string): void
  (e: 'problem-select', index: number, method?: number): void
  (e: 'rerun', example?: string): void
  (e: 'ask-step', payload: { method: number; step: number; event: string; description: string; trace: DemoTrace }): void
  (e: 'seek', ms?: number): void
  (e: 'expand'): void
  (e: 'suggest', text: string): void
  (e: 'open-reference', reference: Record<string, unknown>): void
}>()

const playerRef = ref<InstanceType<typeof VisualizationPlayerV2> | null>(null)
const noteBox = ref<HTMLElement>()
let noteScroll = 0
const demoOpen = ref(false)
const noteOpen = ref(false)
const refsOpen = ref(false)
const hasTrace = computed(() => !!props.trace)
const noteRefs = computed(() =>
  Array.isArray(props.note?.references) ? (props.note!.references as Record<string, unknown>[]) : [],
)

watch(
  () => props.video?.id,
  () => {
    demoOpen.value = false
    noteOpen.value = false
  },
)
watch(
  () => props.note?.id,
  () => {
    refsOpen.value = false
  },
)
watch(
  () => [props.tab, props.trace, props.note] as const,
  ([tab]) => {
    if (tab === 'demo' && props.trace) demoOpen.value = true
    if (tab === 'note' && props.note) noteOpen.value = true
  }, { immediate: true },
)
watch(
  () => props.expanded,
  (value) => {
    if (value) demoOpen.value = true
  },
)
watch(noteOpen, (open, before) => {
  if (before && noteBox.value) noteScroll = noteBox.value.scrollTop
  if (open) {
    nextTick(() => {
      if (noteBox.value) noteBox.value.scrollTop = noteScroll
    })
  }
})

function clock(ms: number) {
  const total = Math.max(0, Math.floor(ms / 1000))
  const h = Math.floor(total / 3600)
  const m = Math.floor(total / 60) % 60
  const s = total % 60
  const two = (n: number) => String(n).padStart(2, '0')
  return h ? `${h}:${two(m)}:${two(s)}` : `${two(m)}:${two(s)}`
}

function selectVideo(id: string) {
  emit('update:tab', 'video')
  emit('select-video', id)
}

function toggleDemo() {
  demoOpen.value = !demoOpen.value
  if (!demoOpen.value) {
    playerRef.value?.pause?.()
    emit('update:tab', noteOpen.value && props.note ? 'note' : 'video')
  } else {
    emit('update:tab', 'demo')
  }
}

function toggleNote() {
  noteOpen.value = !noteOpen.value
  if (noteOpen.value) {
    emit('update:tab', 'note')
    nextTick(() => {
      if (noteBox.value) noteBox.value.scrollTop = noteScroll
    })
  } else if (props.tab === 'note') {
    emit('update:tab', demoOpen.value && props.trace ? 'demo' : 'video')
  }
}

function seekOriginal(ms?: number) {
  let target = ms
  if (target === undefined) {
    const refs = Array.isArray(props.trace?.source_refs)
      ? (props.trace!.source_refs as Record<string, unknown>[])
      : []
    const first = refs.find((item) => typeof item.start_ms === 'number')
    if (first) target = Number(first.start_ms)
  }
  emit('seek', target)
}

function referenceLabel(reference: Record<string, unknown>) {
  if (reference.type === 'visualization') return reference.example ? '演示 · 自定义案例' : '演示 · 原始案例'
  if (reference.type === 'video' && typeof reference.start_ms === 'number') {
    return '原片 ' + clock(reference.start_ms)
  }
  if (reference.type === 'video') return '原片相关片段'
  return '来源'
}

function exportNote() {
  const note = props.note
  if (!note) return
  const blob = new Blob([note.content || ''], { type: 'text/markdown;charset=utf-8' })
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = (note.title || '学习笔记').replace(/[\\/:*?"<>|]+/g, '_') + '.md'
  link.click()
  URL.revokeObjectURL(url)
}

defineExpose({
  snapshot() {
    return playerRef.value?.snapshot?.() ?? { method: 0, step: 0, playing: true, interactionSeq: 0 }
  },
  locate(step: number, method = 0) {
    demoOpen.value = true
    emit('update:tab', 'demo')
    nextTick(() => playerRef.value?.locate(step, method))
  },
})
</script>

<template>
  <section class="learning-pane" :class="{ expanded }" aria-label="学习资料">
    <section class="side-section video-section" aria-label="会话视频">
      <header class="section-head">
        <Film aria-hidden="true" />
        <strong>会话视频</strong>
        <small>{{ videos.length }}</small>
      </header>
      <p v-if="!videos.length" class="empty-hint">
        在聊天中粘贴 B 站单视频链接或上传本地视频后，这里显示解析进度。
      </p>
      <ul v-else class="video-list">
        <li
          v-for="(v, i) in videos"
          :key="v.id"
          :class="{ current: v.id === video?.id }"
          :title="v.title + '（单击切换，双击打开原片）'"
        >
          <div class="video-row">
            <button
              type="button"
              class="video-pick"
              :aria-pressed="v.id === video?.id"
              @click="selectVideo(v.id)"
              @dblclick="emit('open-video', v)"
            >
              <span class="video-title">{{ i + 1 }}. {{ v.title || '在线视频' }}</span>
              <small v-if="v.duration_ms">{{ clock(v.duration_ms) }}</small>
            </button>
            <button
              type="button"
              class="open-video"
              title="打开原片"
              aria-label="打开原片"
              @click.stop="emit('open-video', v)"
            >
              <ExternalLink />
            </button>
          </div>
          <VideoProgress :video="v" @changed="emit('changed')" />
        </li>
      </ul>
      <div v-if="video || trace || note" class="video-folds">
        <section class="side-fold" :class="{ open: demoOpen }">
          <button
            type="button"
            class="fold-head"
            :aria-expanded="demoOpen"
            aria-controls="side-demo-body"
            @click="toggleDemo"
          >
            <Sparkles aria-hidden="true" />
            <strong>动态演示</strong>
            <small v-if="!demoOpen && traceMeta" class="fold-meta">
              · {{ traceMeta.title || trace?.algorithm }}
            </small>
            <span v-else-if="!demoOpen && hasTrace" class="fold-meta">· 已有</span>
            <ChevronUp v-if="demoOpen" class="caret" aria-hidden="true" />
            <ChevronDown v-else class="caret" aria-hidden="true" />
          </button>
          <div v-show="demoOpen" id="side-demo-body" class="fold-body">
            <div v-if="trace?.spec.problems && trace.spec.problems.items.length > 1" role="group" class="topics" aria-label="选择题目">
              <button v-for="(item, i) in trace.spec.problems.items" :key="i" type="button"
                :aria-pressed="i === trace.spec.problems.index" :disabled="busy || asking"
                :title="item.methods.join(' · ')" @click="emit('problem-select', i)">
                <strong>{{ item.title }}</strong>
                <small v-if="pendingProblem === i" role="status">加载中…</small>
                <small v-else-if="!trace.spec.problems.ids[i]">点击生成</small>
              </button>
            </div>
            <div v-if="trace?.spec.pending_methods?.length" class="topics pending" role="group" aria-label="待生成解法">
              <button v-for="(name, i) in trace.spec.pending_methods" :key="i" type="button"
                :disabled="busy || asking" @click="emit('problem-select', trace.spec.problems?.index ?? 0, i)">
                {{ pendingProblem === -i - 1 ? '正在补生成…' : '补生成 · ' + name }}
              </button>
            </div>
            <VisualizationPlayerV2
              v-if="trace"
              ref="playerRef"
              :trace="trace"
              :title="traceMeta?.title || undefined"
              :busy="busy"
              :can-seek="!!video"
              :expanded="expanded"
              @rerun="emit('rerun', $event)"
              @ask-step="emit('ask-step', $event)"
              @seek="seekOriginal"
              @expand="emit('expand')"
            />
            <div v-else class="placeholder">
              <Lightbulb aria-hidden="true" />
              <h3>还没有动态演示</h3>
              <p>
                在对话中让助手用视频里的例子演示算法步骤，例如
                <code>用视频里的例子做一个动态演示</code>。
              </p>
              <button
                v-if="canGenerateDemo"
                type="button"
                class="primary"
                @click="emit('suggest', '用视频里的例子做一个动态演示')"
              >
                <Plus />请助手生成演示
              </button>
            </div>
          </div>
        </section>
  
        <section class="side-fold" :class="{ open: noteOpen }">
          <button
            type="button"
            class="fold-head"
            :aria-expanded="noteOpen"
            aria-controls="side-note-body"
            @click="toggleNote"
          >
            <FileText aria-hidden="true" />
            <strong>学习笔记</strong>
            <small v-if="note" class="fold-meta">· {{ note.title || '学习笔记' }}</small>
            <ChevronUp v-if="noteOpen" class="caret" aria-hidden="true" />
            <ChevronDown v-else class="caret" aria-hidden="true" />
          </button>
          <div v-show="noteOpen" id="side-note-body" class="fold-body">
            <div v-if="note" ref="noteBox" class="note">
              <div class="note-actions">
                <button type="button" class="ghost" @click="exportNote"><Download />导出 Markdown</button>
              </div>
              <MarkdownText :source="note.content" />
              <div v-if="noteRefs.length" class="note-refs">
                <button
                  type="button"
                  class="refs-toggle"
                  :aria-expanded="refsOpen"
                  @click="refsOpen = !refsOpen"
                >
                  <strong>相关来源</strong>
                  <small>{{ noteRefs.length }}</small>
                  <ChevronUp v-if="refsOpen" class="caret" aria-hidden="true" />
                  <ChevronDown v-else class="caret" aria-hidden="true" />
                </button>
                <div v-show="refsOpen" class="refs-list">
                  <button
                    v-for="(item, i) in noteRefs"
                    :key="i"
                    type="button"
                    @click="emit('open-reference', item)"
                  >{{ referenceLabel(item) }}</button>
                </div>
              </div>
            </div>
            <div v-else class="placeholder">
              <FileText aria-hidden="true" />
              <h3>还没有学习笔记</h3>
              <p>让助手根据当前视频整理思路、案例、关键步骤和易错点，笔记会标注来源并支持导出 Markdown。</p>
              <button
                v-if="canGenerateNote"
                type="button"
                class="primary"
                @click="emit('suggest', '整理这个视频的学习笔记')"
              >
                <Plus />请助手生成笔记
              </button>
            </div>
          </div>
        </section>
      </div>
    </section>

  </section>
</template>

<style scoped>
.topics { display:flex; flex-wrap:wrap; gap:8px; margin:12px 14px 0; padding-bottom:10px; border-bottom:1px solid #e3ebf4 }
.topics button { flex:1 1 130px; min-width:0; max-width:100%; padding:8px 12px; border-radius:10px; color:#435c77; background:#f3f6fa; font-size:14px; flex-wrap:wrap; overflow-wrap:anywhere }
.pending button { flex:0 1 auto; background:white; color:#075ab4; border:1px dashed #8ab7e8 }
.topics button[aria-pressed=true] { background:#0b68ca; color:white }
.topics small { color:#536987; font-size:12px }
.topics button[aria-pressed=true] small { color:inherit }
.learning-pane {
  width: 100%;
  height: 100%;
  min-width: 0;
  min-height: 0;
  box-sizing: border-box;
  display: flex;
  flex-direction: column;
  background: #f7f9f8;
  color: var(--ink, #173e36);
  overflow-x: hidden;
  overflow-y: auto;
  font-size: 13px;
}
.side-section {
  flex: none;
  width: 100%;
  max-width: 100%;
  min-width: 0;
  box-sizing: border-box;
  padding: 14px 14px 6px;
}
.section-head {
  display: flex;
  align-items: center;
  gap: 6px;
  margin-bottom: 8px;
}
.section-head svg {
  width: 16px;
  height: 16px;
  color: var(--main, #127457);
}
.section-head strong {
  font-size: 14px;
}
.section-head small {
  margin-left: auto;
  color: var(--muted, #647870);
  font-weight: 400;
}
.empty-hint {
  margin: 0;
  padding: 4px 2px 8px;
  color: var(--muted, #647870);
  font-size: 12px;
  line-height: 1.7;
}
.video-list {
  list-style: none;
  margin: 0;
  padding: 0;
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 4px;
  min-width: 0;
  max-width: 100%;
}
.video-list li {
  box-sizing: border-box;
  width: 100%;
  min-width: 0;
  max-width: 100%;
  padding: 4px 4px 8px;
  border: 1px solid transparent;
  border-radius: 12px;
  cursor: pointer;
  background: transparent;
  opacity: 0.38;
  filter: grayscale(0.35);
  transition: background-color 0.15s ease, opacity 0.15s ease, border-color 0.15s ease;
  overflow: hidden;
}
.video-list li:hover {
  opacity: 0.72;
  background: #f1f7f4;
}
.video-list li .video-title {
  color: var(--muted, #647870);
  font-weight: 400;
}
.video-list li.current {
  opacity: 1;
  filter: none;
  background: #cfe9dc;
  border-color: #7db99f;
  box-shadow: inset 4px 0 0 var(--main, #127457), 0 2px 10px #1274571a;
}
.video-list li.current .video-title {
  color: var(--main, #127457);
  font-weight: 600;
}
.video-row {
  display: flex;
  align-items: center;
  gap: 2px;
  min-width: 0;
  max-width: 100%;
}
.video-pick {
  flex: 1;
  min-width: 0;
  max-width: 100%;
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 7px 8px;
  border: 0;
  border-radius: 8px;
  background: none;
  text-align: left;
  cursor: pointer;
  color: inherit;
  overflow: hidden;
}
.video-pick:hover {
  background: #102e2610;
}
.video-title {
  flex: 1;
  min-width: 0;
  display: block;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  font-size: 13px;
}
.video-pick small {
  color: var(--muted, #647870);
  font-variant-numeric: tabular-nums;
  flex: none;
}
.open-video {
  flex: none;
  padding: 5px;
  border: 0;
  border-radius: 7px;
  background: none;
  color: var(--muted, #647870);
  cursor: pointer;
  display: inline-flex;
}
.open-video:hover {
  background: #102e2610;
  color: var(--main, #127457);
}
.open-video svg {
  width: 15px;
  height: 15px;
}
.video-folds {
  margin-top: 4px;
  min-width: 0;
  max-width: 100%;
}
.side-fold {
  flex: none;
  width: 100%;
  max-width: 100%;
  min-width: 0;
  box-sizing: border-box;
  margin: 6px 0 0;
  border: 1px solid var(--line, #dfe7e2);
  border-radius: 12px;
  background: #fff;
  overflow: hidden;
}
.video-folds .side-fold:last-child {
  margin-bottom: 2px;
}
.side-fold.open {
  box-shadow: 0 4px 16px #173e360a;
}
.fold-head {
  width: 100%;
  min-width: 0;
  max-width: 100%;
  box-sizing: border-box;
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 10px 12px;
  border: 0;
  background: #fbfdfc;
  color: var(--ink, #173e36);
  font-size: 13px;
  text-align: left;
  cursor: pointer;
  overflow: hidden;
}
.fold-head:hover {
  background: #f1f7f4;
}
.fold-head svg {
  width: 16px;
  height: 16px;
  flex: none;
  color: var(--main, #127457);
}
.fold-head strong {
  font-weight: 600;
  flex: none;
}
.fold-meta {
  flex: 1;
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  color: var(--muted, #647870);
  font-size: 12px;
}
.fold-head .caret {
  margin-left: auto;
  color: var(--muted, #647870);
  width: 15px;
  height: 15px;
}
.fold-body {
  border-top: 1px solid var(--line, #dfe7e2);
  min-width: 0;
  min-height: 0;
  max-width: 100%;
  overflow-x: hidden;
}
.fold-body :deep(.viz-player) {
  height: auto;
  max-height: 72vh;
}
.placeholder {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 8px;
  padding: 22px 14px;
  text-align: center;
  color: var(--muted, #647870);
  min-width: 0;
  max-width: 100%;
  box-sizing: border-box;
}
.placeholder > svg {
  width: 26px;
  height: 26px;
  color: var(--main, #127457);
}
.placeholder h3 {
  margin: 0;
  font-size: 15px;
  color: var(--ink, #173e36);
}
.placeholder p {
  max-width: 100%;
  margin: 0;
  font-size: 12px;
  line-height: 1.7;
  overflow-wrap: anywhere;
  word-break: break-word;
}
.placeholder h3,
.placeholder button {
  max-width: 100%;
  overflow-wrap: anywhere;
}
.placeholder code {
  background: var(--soft, #e4f3eb);
  padding: 1px 5px;
  border-radius: 5px;
}
.placeholder .primary {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 7px 13px;
  border: 0;
  border-radius: 9px;
  background: var(--main, #127457);
  color: #fff;
  font-size: 12px;
  cursor: pointer;
}
.placeholder .primary:hover {
  background: #07513c;
}
.note {
  padding: 10px 14px 14px;
  background: #fff;
  min-width: 0;
  max-width: 100%;
  box-sizing: border-box;
  overflow-x: hidden;
  overflow-wrap: anywhere;
  word-break: break-word;
}
.note :deep(.prose) {
  max-width: 100%;
  min-width: 0;
  overflow-wrap: anywhere;
  word-break: break-word;
}
.note :deep(.prose :is(h1, h2, h3, h4, h5, h6)) {
  overflow-wrap: anywhere;
  word-break: break-word;
}
.note :deep(.prose pre),
.note :deep(.prose table) {
  max-width: 100%;
}
.note-actions {
  display: flex;
  justify-content: flex-end;
  margin-bottom: 4px;
}
.ghost {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 4px 9px;
  border: 1px solid var(--line, #dfe7e2);
  border-radius: 8px;
  background: #fff;
  color: var(--ink, #173e36);
  font-size: 12px;
  cursor: pointer;
}
.ghost svg {
  width: 13px;
  height: 13px;
}
.note-refs {
  margin-top: 14px;
  padding-top: 8px;
  border-top: 1px solid var(--line, #dfe7e2);
}
.refs-toggle {
  width: 100%;
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 4px 2px;
  border: 0;
  background: none;
  color: var(--ink, #173e36);
  text-align: left;
  cursor: pointer;
}
.refs-toggle strong {
  font-size: 12px;
  font-weight: 600;
}
.refs-toggle small {
  color: var(--muted, #647870);
  font-size: 11px;
}
.refs-toggle .caret {
  margin-left: auto;
  width: 14px;
  height: 14px;
  color: var(--muted, #647870);
}
.refs-list {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  padding: 6px 0 2px;
}
.refs-list button {
  border: 1px solid #c7d2fe;
  background: #eef2ff;
  color: #4338ca;
  border-radius: 999px;
  padding: 3px 9px;
  font-size: 11px;
  cursor: pointer;
}
</style>
