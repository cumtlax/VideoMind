<script setup lang="ts">
import { computed } from 'vue'
import CopyButton from './CopyButton.vue'

const props = defineProps<{ sentAt: string; text: string; label: string }>()
const date = computed(() => new Date(props.sentAt))
</script>

<template>
  <div class="message-actions">
    <time v-if="Number.isFinite(date.getTime())" :datetime="sentAt" :title="date.toLocaleString('zh-CN')">
      {{ date.toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit', hour12: false }) }}
    </time>
    <CopyButton :text="text" :label="label" />
  </div>
</template>
