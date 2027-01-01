<script setup lang="ts">
import { computed, ref } from 'vue'
import type { TreeLayout } from './trace'

const props = defineProps<{ layout: TreeLayout }>()
const focusPath = ref(false)

const shown = computed(() => {
  const layout = props.layout
  if (!focusPath.value) return layout
  const ids = new Set(layout.nodes.filter((node) => node.onPath || node.active).map((node) => node.id))
  const nodes = layout.nodes.filter((node) => ids.has(node.id))
  const links = layout.links.filter((link) => ids.has(link.from.id) && ids.has(link.to.id))
  return { ...layout, nodes, links }
})
const pad = 18
const radius = 13
function transformY(y: number) {
  return y + pad + radius
}
</script>

<template>
  <figure class="tree">
    <figcaption>
      <span>递归树</span>
      <label class="toggle">
        <input v-model="focusPath" type="checkbox" />仅看当前路径
      </label>
    </figcaption>
    <div class="tree-scroll" tabindex="0" aria-label="递归树，显示已创建的节点">
      <svg
        :viewBox="`0 0 ${shown.width + pad * 2} ${shown.height + pad * 2}`"
        :width="shown.width + pad * 2"
        :height="shown.height + pad * 2"
        role="img"
        aria-label="递归树：亮色节点为当前调用路径"
      >
        <g v-for="(link, i) in shown.links" :key="'l' + i" class="link" :class="{ on: link.to.onPath }">
          <line :x1="link.from.x + pad" :y1="transformY(link.from.y)" :x2="link.to.x + pad" :y2="transformY(link.to.y)" />
        </g>
        <g
          v-for="node in shown.nodes"
          :key="node.id"
          class="node"
          :class="{ active: node.active, path: node.onPath, complete: node.complete }"
        >
          <circle :cx="node.x + pad" :cy="transformY(node.y)" :r="radius" />
          <text :x="node.x + pad" :y="transformY(node.y) + 4" text-anchor="middle">{{ node.choice ?? '∅' }}</text>
        </g>
      </svg>
    </div>
  </figure>
</template>

<style scoped>
.tree {
  margin: 0;
  min-width: 0;
}
figcaption {
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 12px;
  color: var(--viz-muted);
  margin-bottom: 4px;
}
.toggle {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  cursor: pointer;
}
.toggle input {
  width: auto;
  accent-color: var(--viz-primary);
}
.tree-scroll {
  overflow: auto;
  max-height: 260px;
  background: var(--viz-content);
  border: 1px solid var(--viz-line);
  border-radius: 10px;
  padding: 2px;
}
svg {
  display: block;
  width: auto;
  height: auto;
  max-width: none;
  flex: none;
}
.link line {
  stroke: var(--viz-excluded);
  stroke-width: 1.5;
}
.link.on line {
  stroke: var(--viz-primary);
  stroke-width: 2;
}
.node circle {
  fill: #fff;
  stroke: var(--viz-excluded);
  stroke-width: 1.6;
  transition: fill 0.2s ease, stroke 0.2s ease;
}
.node text {
  font: 600 12px ui-monospace, monospace;
  fill: var(--viz-ink);
}
.node.path circle {
  fill: #e0e7ff;
  stroke: var(--viz-primary);
}
.node.complete circle {
  fill: #f8fafc;
  opacity: 0.55;
}
.node.complete text {
  opacity: 0.5;
}
.node.active circle {
  fill: var(--viz-compare);
  stroke: #b45309;
  stroke-width: 2.4;
}
@media (prefers-reduced-motion: reduce) {
  .node circle {
    transition: none;
  }
}
</style>
