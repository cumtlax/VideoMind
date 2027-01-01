import type { VisualizationCommand } from './types'

type FrozenStep = { visualization_id: string; revision: number; step: number }

export function sameStep(a?: FrozenStep, b?: FrozenStep) {
  return a?.visualization_id === b?.visualization_id && a?.revision === b?.revision && a?.step === b?.step
}

export interface CommandGuard {
  /** 重试或同一 request_id 重放，不自动操作播放器。 */
  retried: boolean
  epochAtSend: number
  epochNow: number
  activeId?: string | null
  activeRevision?: number | null
  sequenceAtSend: number
  sequenceNow: number
  applied: string[]
}

export type CommandDecision = { ok: true } | { ok: false; reason: string }

/** 判断服务端定位指令能否自动执行；不满足时调用方只展示可点击的定位按钮。 */
export function canAutoApply(command: VisualizationCommand | null | undefined, guard: CommandGuard): CommandDecision {
  if (!command || command.type !== 'locate') return { ok: false, reason: '指令类型无效' }
  if (!Number.isInteger(command.step) || command.step < 0) return { ok: false, reason: '目标步骤无效' }
  if (guard.applied.includes(command.command_id)) return { ok: false, reason: '该指令已执行过' }
  if (guard.retried) return { ok: false, reason: '重试或重放请求不自动操作播放器' }
  if (guard.epochAtSend !== guard.epochNow) return { ok: false, reason: '请求期间已切换会话或视频' }
  if (!guard.activeId || guard.activeId !== command.visualization_id) return { ok: false, reason: '当前演示版本与指令不一致' }
  if ((guard.activeRevision ?? 1) !== command.revision) return { ok: false, reason: '当前修订与指令不一致' }
  if (guard.sequenceNow !== guard.sequenceAtSend) return { ok: false, reason: '用户已手动跳转或改例' }
  return { ok: true }
}
