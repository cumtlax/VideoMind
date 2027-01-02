import test from 'node:test'
import assert from 'node:assert/strict'
import { canAutoApply, sameStep } from '../src/visualization/command.ts'

const command = {
  type: 'locate', command_id: 'cmd-1', visualization_id: 'viz-1', example: '[2]', step: 12,
}
const guard = {
  retried: false, epochAtSend: 1, epochNow: 1, activeId: 'viz-1', activeExample: '[2]',
  sequenceAtSend: 3, sequenceNow: 3, applied: [],
}

test('同输入同一步不同解法分别冻结', () => {
  assert.equal(sameStep(command, { ...command, method: 1 }), false)
  assert.equal(sameStep(command, { ...command, method: 0 }), true)
})

test('当前前台请求且未被打断时自动执行定位', () => {
  assert.deepEqual(canAutoApply(command, guard), { ok: true })
})

test('重试或重放、切换会话/视频、输入不一致时不自动执行', () => {
  assert.equal(canAutoApply({ ...command, command_id: 'x' }, { ...guard, retried: true }).ok, false)
  assert.equal(canAutoApply(command, { ...guard, epochNow: 2 }).ok, false)
  assert.equal(canAutoApply(command, { ...guard, activeId: 'viz-2' }).ok, false)
  assert.equal(canAutoApply(command, { ...guard, activeExample: '[1]' }).ok, false)
})

test('用户手动跳转或改例后只展示可点击按钮', () => {
  const manual = canAutoApply(command, { ...guard, sequenceNow: 4 })
  assert.equal(manual.ok, false)
  assert.match(manual.reason, /手动/)
})

test('同一指令至多执行一次，非法输入拒绝', () => {
  assert.equal(canAutoApply(command, { ...guard, applied: ['cmd-1'] }).ok, false)
  assert.equal(canAutoApply({ ...command, step: -1 }, guard).ok, false)
  assert.equal(canAutoApply({ ...command, step: 1.5 }, guard).ok, false)
  assert.equal(canAutoApply(null, guard).ok, false)
  assert.equal(canAutoApply({ ...command, type: 'scroll' }, guard).ok, false)
})

test('重试只复用同一演示同一输入的同一步', () => {
  const ref = { visualization_id: 'A', example: '[1]', step: 0 }
  assert.ok(sameStep(ref, { ...ref }))
  assert.ok(sameStep(undefined, undefined))
  for (const changed of [undefined, { ...ref, step: 1 }, { ...ref, example: '[2]' }, { ...ref, visualization_id: 'B' }]) {
    assert.equal(sameStep(ref, changed), false)
  }
})
