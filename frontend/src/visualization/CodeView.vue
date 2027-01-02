<script setup lang="ts">
import { computed, nextTick, ref, watch } from 'vue'
import CopyButton from '../CopyButton.vue'
import { Expand, Shrink } from 'lucide-vue-next'
import type { DemoCode } from './types'

const props = defineProps<{ code: DemoCode; step: number; activeLineId?: string | null }>()
const active = computed(() => props.activeLineId ? props.code.lines[props.activeLineId] : null)
const box = ref<HTMLElement>()
const expanded = ref(false)
const panel = ref<HTMLElement>()

async function toggleCode() {
  expanded.value = !expanded.value
  await nextTick()
  if (panel.value instanceof HTMLDialogElement) panel.value.showModal()
  panel.value?.querySelector<HTMLButtonElement>('[aria-expanded]')?.focus({ preventScroll: true })
}
// 只给纯文本片段上色，保留原始空白与行号。
const lines = computed(() => {
  const python = /^(python\s*3?|py)$/i.test(props.code.language)
  const comment = python ? '#.*' : '//.*'
  const tokens = new RegExp(String.raw`("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|${comment}|\b(?:class|def|if|else|elif|for|from|import|in|is|not|and|or|while|return|break|continue|yield|lambda|function|const|let|var|new|public|private|static|void|int|bool|auto|True|False|None|true|false|null|nullptr|\d+)\b|\b\w+(?=\s*\())`, 'g')
  return props.code.text.split('\n').map(line =>
    line.split(tokens).map((text, i) => ({
      text, kind: i % 2 === 0 ? '' : /^[#/]/.test(text) ? 'comment' : /^["'\d]/.test(text) ? 'literal' : 'keyword',
    }))
  )
})

watch(lines, () => box.value?.scrollTo(0, 0))

watch([active, lines, expanded, () => props.step], async ([line]) => {
  await nextTick()
  const el = box.value
  if (!el || !line) return
  const row = el.querySelector<HTMLElement>('[data-line="' + line + '"]')
  if (row) el.scrollTop = row.offsetTop - (el.clientHeight - row.offsetHeight) / 2
}, { immediate: true })
</script>

<template>
  <component :is="expanded ? 'dialog' : 'section'" ref="panel" class="code" aria-label="教学代码"
    @cancel.prevent="toggleCode" @keydown.stop>
    <header>
      <strong>{{ code.language === 'cpp' ? 'C++' : code.language }}</strong>
      <span>{{ code.ref }}</span>
      <CopyButton :text="code.text" label="复制代码" />
      <button type="button" :aria-expanded="expanded" @click="toggleCode">
        <component :is="expanded ? Shrink : Expand" :size="14" />{{ expanded ? '收起代码' : '展开代码' }}
      </button>
    </header>
    <div ref="box" class="code-scroll" tabindex="0" aria-label="参考代码，高亮当前执行行">
      <div class="listing" :style="{ '--digits': Math.max(3, String(lines.length).length) + 'ch' }">
        <div v-for="(line, i) in lines" :key="i" class="line" :class="{ active: i + 1 === active }" :data-line="i + 1">
          <span class="no" aria-hidden="true">{{ i + 1 }}</span>
          <pre><span v-for="(token, j) in line" :key="j" :class="token.kind">{{ token.text }}</span></pre>
        </div>
      </div>
    </div>
  </component>
</template>

<style scoped>
.code { margin:0; min-width:0; min-height:0 }
dialog.code { width:min(900px,94vw); max-width:94vw; margin:auto; border:1px solid var(--viz-line); box-shadow:0 18px 64px #14294333; color:inherit }
dialog::backdrop { background:#14294366 }
dialog.code .code-scroll { max-height:74dvh; font-size:14px }
header, button { display:flex; align-items:center; flex-wrap:wrap; gap:6px; font-size:12px }
header { color:var(--viz-muted); margin-bottom:8px }
header > span { margin-right:auto }
button { color:#36577d; background:transparent; border:0; padding:5px; border-radius:6px; cursor:pointer }
button:hover { background:#edf5ff }
.code-scroll {
  overflow:auto;
  background:#fbfdff;
  border:1px solid var(--viz-line);
  border-radius:10px;
  padding:5px 0;
  position:relative;
  max-height:360px;
  font:13px/1.5 ui-monospace, SFMono-Regular, Consolas, monospace;
}
.listing { width:max-content; min-width:100% }
.line { display:flex; padding-right:12px; background:#fbfdff }
.line.active { background:#dfedff }
.no {
  position:sticky; left:0; flex:none; box-sizing:content-box;
  width:var(--digits); white-space:nowrap; overflow-wrap:normal;
  padding:0 10px 0 6px; border-left:3px solid transparent;
  text-align:right; color:var(--viz-muted); background:inherit; user-select:none;
}
.active .no { border-left-color:var(--viz-primary) }
pre { margin:0; font:inherit; color:#163453; background:none; padding:0; white-space:pre; tab-size:4 }
.keyword { color:#6441b5 }
.literal { color:#00694f }
.comment { color:#587186 }
</style>
