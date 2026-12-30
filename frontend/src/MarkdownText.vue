<script setup lang="ts">
import { computed } from 'vue'
import { renderMarkdown } from './markdown'

const props = defineProps<{ source: string; summary?: boolean }>()
const html = computed(() => renderMarkdown(props.source, props.summary))
</script>

<template>
  <div class="prose" v-html="html"></div>
</template>

<style>
.prose {
  max-width: 78ch;
  min-width: 0;
  line-height: 1.8;
  overflow-wrap: anywhere;
}
.prose :where(p, ul, ol, blockquote, pre, table, hr) {
  margin: 0.8em 0;
  color: inherit;
}
.prose :is(h1, h2, h3, h4, h5, h6) {
  color: var(--ink);
  margin: 1.35em 0 0.5em;
  line-height: 1.4;
  text-wrap: balance;
  font-size: 1.08em;
}
.prose h1 { font-size: 1.45em }
.prose h2 { font-size: 1.25em }
.prose strong { color: var(--ink); font-weight: 650 }
.prose :is(ul, ol) { padding-inline-start: 1.5em }
.prose li + li { margin-top: 0.48em }
.prose li::marker { color: var(--main); font-weight: 600 }
.prose :is(p, li) { text-wrap: pretty }
.prose > p:first-child {
  color: var(--ink);
}
.prose blockquote {
  border-inline-start: 3px solid #7fbfa5;
  border-radius: 0 8px 8px 0;
  background: var(--wash);
  padding: 0.55em 0.9em;
  color: #405e56;
  font-size: 0.93em;
}
.prose :is(ul, ol) {
  padding-inline-start: 1.4em;
}
.prose li + li {
  margin-top: 0.35em;
}
.prose a {
  display: inline;
  padding: 0;
  color: var(--main);
  text-decoration: underline;
  text-underline-offset: 0.18em;
}
.prose code {
  background: var(--wash);
  border-radius: 4px;
  padding: 0.1em 0.33em;
  font: 0.92em/1.6 Consolas, monospace;
}
.prose pre, .prose table {
  display: block;
  max-width: 100%;
  overflow-x: auto;
}
.prose pre {
  white-space: pre;
  border-radius: 10px;
  background: #17332d;
  color: #f0faf6;
  padding: 0.9em 1.1em;
  line-height: 1.6;
}
.prose pre code { background: none; padding: 0 }
.prose table { border-collapse: collapse; font-size: 0.95em }
.prose :is(th, td) {
  border: 1px solid var(--line);
  padding: 0.42em 0.85em;
  min-width: 6em;
  text-align: start;
}
.prose th { background: var(--wash) }
.prose hr { border: 0; border-top: 1px solid var(--line) }
.prose :is(:first-child) { margin-top: 0 }
.prose :is(:last-child) { margin-bottom: 0 }
</style>
