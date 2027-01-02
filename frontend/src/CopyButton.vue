<script setup lang="ts">
import { onUnmounted, ref } from 'vue'
import { Check, Copy } from 'lucide-vue-next'

const props = defineProps<{ text: string; label: string }>()
const status = ref('')
let timer: ReturnType<typeof setTimeout>
onUnmounted(() => clearTimeout(timer))

async function copyText() {
  try {
    await navigator.clipboard.writeText(props.text)
    status.value = '已复制'
  } catch {
    status.value = '请手动复制'
  }
  clearTimeout(timer)
  timer = setTimeout(() => { status.value = '' }, 2200)
}

</script>

<template>
  <button type="button" :aria-label="label" :title="label" @click="copyText">
    <Check v-if="status === '已复制'" aria-hidden="true" />
    <Copy v-else aria-hidden="true" />
    <span aria-live="polite">{{ status || '复制' }}</span>
  </button>
</template>

<style scoped>
svg { width: 14px; height: 14px }
</style>
