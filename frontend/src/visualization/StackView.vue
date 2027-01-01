<script setup lang="ts">
import type { StackFrame } from './types'

defineProps<{ stack: StackFrame[] }>()
</script>

<template>
  <figure class="stack">
    <figcaption>调用栈<span>{{ stack.length }} 层</span></figcaption>
    <ol v-if="stack.length" reversed>
      <li
        v-for="entry in [...stack].reverse()"
        :key="entry.depth"
        :class="{ top: entry === stack[stack.length - 1] }"
      >
        <span class="depth">深度 {{ entry.depth }}</span>
        <code>{{ entry.node }}</code>
        <small>i = {{ entry.i ?? '—' }}</small>
      </li>
    </ol>
    <p v-else class="empty">空栈</p>
  </figure>
</template>

<style scoped>
.stack {
  margin: 0;
  min-width: 0;
}
figcaption {
  display: flex;
  justify-content: space-between;
  font-size: 12px;
  color: var(--viz-muted);
  margin-bottom: 4px;
}
figcaption span {
  color: var(--viz-muted);
}
ol {
  list-style: none;
  margin: 0;
  padding: 0;
  display: grid;
  gap: 4px;
}
li {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 5px 9px;
  border: 1px solid var(--viz-line);
  border-radius: 8px;
  background: var(--viz-content);
  font-size: 12px;
}
li.top {
  border-color: var(--viz-primary);
  background: #eef2ff;
  font-weight: 600;
}
.depth {
  color: var(--viz-muted);
}
code {
  font-family: ui-monospace, monospace;
}
small {
  margin-left: auto;
  color: var(--viz-muted);
}
.empty {
  font-size: 12px;
  color: var(--viz-muted);
  padding: 6px 0;
  margin: 0;
}
</style>
