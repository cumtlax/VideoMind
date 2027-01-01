<script setup lang="ts">
import { ref } from 'vue'
import { ArrowUp, Film, Plus, X } from 'lucide-vue-next'

const props = defineProps<{
  draft: string
  attachment?: File
  busy?: boolean
  placeholder?: string
}>()
const emit = defineEmits<{
  (e: 'update:draft', value: string): void
  (e: 'update:attachment', value: File | undefined): void
  (e: 'send'): void
  (e: 'error', message: string): void
}>()

const picker = ref<HTMLInputElement>()
const input = ref<HTMLTextAreaElement>()
const dragging = ref(false)

function attach(files: FileList | null) {
  dragging.value = false
  if (!files?.length || props.busy) return
  if (files.length !== 1 || props.attachment) {
    emit('error', '一次只能添加一个视频，请先发送或移除已有附件。')
    return
  }
  if (!/\.(mp4|mkv|webm|avi|mov|m4v|mts|ts)$/i.test(files[0].name)) {
    emit('error', '请选择视频文件，如 MP4、MOV 或 WebM。')
    return
  }
  emit('error', '')
  emit('update:attachment', files[0])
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
  dragging.value = !props.busy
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
function key(event: KeyboardEvent) {
  if (event.isComposing || event.keyCode === 229 || event.shiftKey) return
  if (event.key === 'Enter') {
    event.preventDefault()
    if (!event.repeat) emit('send')
  }
}
function focus() {
  input.value?.focus()
}
defineExpose({ focus })
</script>

<template>
  <form
    class="composer"
    :class="{ dragging }"
    @submit.prevent="emit('send')"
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
      <button type="button" aria-label="移除视频附件" @click="emit('update:attachment', undefined)"><X /></button>
    </div>
    <textarea
      ref="input"
      name="content"
      :readonly="busy"
      :value="draft"
      rows="2"
      aria-label="输入问题"
      maxlength="12000"
      :placeholder="placeholder || (attachment ? '可以附上问题，留空仅解析视频' : '输入问题、粘贴 B 站视频链接或拖入视频')"
      @input="emit('update:draft', ($event.target as HTMLTextAreaElement).value)"
      @keydown="key"
    ></textarea>
    <footer>
      <button
        type="button"
        title="添加视频附件"
        aria-label="添加视频附件"
        :disabled="busy || !!attachment"
        @click="picker?.click()"
      >
        <Plus />
      </button>
      <button class="primary" aria-label="发送问题" :disabled="(!draft.trim() && !attachment) || busy">
        <ArrowUp />
      </button>
    </footer>
  </form>
</template>

<style scoped>
.composer {
  position: relative;
  border: 1px solid #cfded6;
  border-radius: 18px;
  padding: 13px;
  box-shadow: 0 5px 20px #1937280a;
  background: #fff;
}
.composer.dragging {
  background: var(--soft);
  outline: 2px dashed var(--main);
}
.composer textarea {
  width: 100%;
  border: 0;
  resize: vertical;
  min-height: 46px;
  max-height: 20vh;
  outline: none;
  background: none;
  font: inherit;
}
.composer footer {
  display: flex;
  align-items: center;
  gap: 7px;
  font-size: 13px;
  color: var(--muted);
}
.composer footer button:last-child {
  margin-left: auto;
}
.composer .primary {
  padding: 10px;
  border-radius: 50%;
  min-height: unset;
}
.attachment {
  display: flex;
  gap: 7px;
  align-items: center;
  font-size: 13px;
  background: var(--wash);
  border-radius: 10px;
  padding: 2px 6px 2px 12px;
  margin-bottom: 10px;
  color: var(--main);
}
.attachment span {
  overflow: hidden;
  white-space: nowrap;
  text-overflow: ellipsis;
  flex: 1;
}
</style>
