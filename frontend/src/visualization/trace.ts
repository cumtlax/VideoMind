import type { DemoTrace } from './types'

export function approachPoints(text: string) {
  return text.split(/[\n；]+|(?<=。)/u)
    .map(line => line.trim().replace(/^(?:[-*•]\s+|\d+[、.]\s+)/u, ''))
    .filter(Boolean)
}

export function clampStep(trace: DemoTrace, index: number): number {
  const last = Math.max(0, trace.frames.length - 1)
  if (!Number.isFinite(index)) return 0
  return Math.min(last, Math.max(0, Math.trunc(index)))
}

export function stepLabel(index: number): string {
  return index === 0 ? '初始状态' : '第 ' + index + ' 步'
}

function formatValue(value: unknown): string {
  if (value === undefined || value === null) return '—'
  if (Array.isArray(value)) {
    return '[' + value.map(formatValue).join(', ') + ']'
  }
  if (typeof value === 'object') return JSON.stringify(value)
  return String(value)
}

export function variableRows(trace: DemoTrace, index: number) {
  return Object.entries(trace.frames[index]?.variables ?? {}).map(([name, value]) => ({
    name, after: formatValue(value),
  }))
}
