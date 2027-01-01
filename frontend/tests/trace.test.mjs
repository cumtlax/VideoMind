import { isSchemaV2 } from '../src/visualization/types.ts'
import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { dirname, resolve } from 'node:path'
import {
  activePath,
  arrayCells,
  clampStep,
  inputText,
  layoutTree,
  parseDemoInput,
  pointerMarks,
  rangeCaption,
  stepLabel,
  variableRows,
  variantLabel,
  visibleNodes,
} from '../src/visualization/trace.ts'

const here = dirname(fileURLToPath(import.meta.url))
const fixtures = resolve(here, '../../agent/tests/fixtures/visualization')
const load = (name) => JSON.parse(readFileSync(resolve(fixtures, name), 'utf8'))
const closed = load('binary_closed.json')
const halfOpen = load('binary_half_open.json')
const perms = load('permutations.json')

test('S2 夹具是同一份 v2 协议且步数一致', () => {
  for (const trace of [closed, halfOpen, perms]) {
    assert.equal(trace.schema_version, 2)
    assert.equal(trace.total_steps, trace.frames.length - 1)
    for (const [i, frame] of trace.frames.entries()) assert.equal(frame.index, i)
  }
  assert.equal(closed.spec.variant, 'closed')
  assert.equal(halfOpen.spec.variant, 'half_open')
  assert.equal(perms.spec.variant, 'used_array')
})

test('步数与标签边界一致', () => {
  assert.equal(clampStep(closed, -5), 0)
  assert.equal(clampStep(closed, 999), closed.total_steps)
  assert.equal(clampStep(closed, Number.NaN), 0)
  assert.equal(stepLabel(0), '初始状态')
  assert.equal(stepLabel(3), '第 3 步')
  assert.equal(variantLabel(closed), '704 二分查找 · 闭区间')
  assert.equal(variantLabel(halfOpen), '704 二分查找 · 左闭右开')
  assert.equal(variantLabel(perms), '46 全排列 · used 数组')
})

test('二分查找指针与数组状态跟随帧变化', () => {
  assert.deepEqual(pointerMarks(closed, 0), [
    { label: 'L', index: 0 },
    { label: 'R', index: 6 },
  ])
  const compare = closed.frames.findIndex((f) => f.event === 'compare')
  const marks = pointerMarks(closed, compare)
  assert.equal(marks.find((m) => m.label === 'mid').index, 3)
  const cells = arrayCells(closed, compare)
  assert.equal(cells[3].state, 'mid')
  assert.equal(cells[0].state, 'in')
  assert.equal(cells[4].state, 'in')
  const moved = closed.frames.findIndex((f) => f.event === 'move_left')
  const after = arrayCells(closed, moved)
  assert.equal(after[0].state, 'excluded')
  assert.equal(after[3].state, 'excluded')
  assert.equal(after[4].state, 'in')
  assert.equal(pointerMarks(closed, moved).find((m) => m.label === 'L').index, 4)
  const found = closed.frames.length - 1
  assert.equal(arrayCells(closed, found)[4].state, 'found')
  assert.equal(arrayCells(closed, found).filter((c) => c.state === 'excluded').length, 6)
})

test('左闭右开的右边界在数组外', () => {
  assert.equal(halfOpen.frames[0].variables.right, 7)
  const marks = pointerMarks(halfOpen, 0)
  assert.equal(marks.find((m) => m.label === 'R').index, 7)
  assert.equal(rangeCaption(halfOpen, 0), '左闭右开 [0, 7)，目标 9')
  assert.equal(rangeCaption(closed, 0), '闭区间 [0, 6]，目标 9')
})

test('变量按前驱帧计算执行前后差异', () => {
  const moved = closed.frames.findIndex((f) => f.event === 'move_left')
  const rows = variableRows(closed, moved)
  const left = rows.find((r) => r.name === 'left')
  assert.equal(left.before, '0')
  assert.equal(left.after, '4')
  assert.equal(left.changed, true)
  const right = rows.find((r) => r.name === 'right')
  assert.equal(right.changed, false)
  const initial = variableRows(closed, 0).find((r) => r.name === 'left')
  assert.equal(initial.before, '初值')
  assert.equal(initial.initial, true)
  const mid = variableRows(closed, 0).find((r) => r.name === 'mid')
  assert.equal(mid.after, '—')
})

test('全排列 pop_path 后 path 变短但 used 仍置位', () => {
  const pop = perms.frames.findIndex((f) => f.event === 'pop_path')
  const cells = arrayCells(perms, pop)
  assert.equal(cells[2].state, 'active')
  assert.equal(cells[0].state, 'path')
  assert.equal(cells[1].state, 'path')
  const rows = variableRows(perms, pop)
  const path = rows.find((r) => r.name === 'path')
  const used = rows.find((r) => r.name === 'used')
  assert.equal(path.after, '[1, 2]')
  assert.equal(path.changed, true)
  assert.equal(used.after, '[true, true, true]')
  assert.equal(used.changed, false)
  const release = perms.frames.findIndex((f) => f.event === 'release_used')
  assert.equal(variableRows(perms, release).find((r) => r.name === 'used').after, '[true, true, false]')
  const done = variableRows(perms, perms.frames.length - 1)
  assert.equal(done.find((r) => r.name === 'path').after, '[]')
  assert.equal(done.find((r) => r.name === 'used').after, '[false, false, false]')
})

test('递归树只展示已创建节点且标出当前路径', () => {
  const early = 8
  const layout = layoutTree(perms, early)
  const created = visibleNodes(perms.nodes, early)
  assert.equal(layout.nodes.length, created.length)
  assert.ok(layout.nodes.every((n) => n.id in Object.fromEntries(created.map((c) => [c.id, 1]))))
  const frame = perms.frames[early]
  const path = activePath(created, frame.active_node)
  for (const node of layout.nodes) {
    assert.equal(node.onPath, path.has(node.id))
    assert.equal(node.active, node.id === frame.active_node)
  }
  const full = layoutTree(perms, perms.frames.length - 1)
  assert.equal(full.nodes.length, perms.nodes.length)
  assert.ok(full.links.length === perms.nodes.length - 1)
  assert.equal(full.maxDepth, 3)
})

test('工作区仅接收包含帧的新版轨迹，旧动画交给历史播放器', () => {
  assert.ok(isSchemaV2(perms))
  assert.equal(isSchemaV2({ ...perms, schema_version: 1 }), false)
  assert.equal(isSchemaV2({ ...perms, frames: [] }), false)
  assert.equal(isSchemaV2(null), false)
})

test('输入文本先在前端校验再转数值', () => {
  assert.deepEqual(parseDemoInput(closed, '1, 3, 5, 7', '9'), {
    ok: true,
    input: { nums: [1, 3, 5, 7], target: 9 },
  })
  assert.deepEqual(parseDemoInput(closed, '-5 0 12', '-5'), { ok: true, input: { nums: [-5, 0, 12], target: -5 } })
  assert.equal(parseDemoInput(closed, '1, 2.5', '2').ok, false)
  assert.equal(parseDemoInput(closed, '1, abc', '2').ok, false)
  assert.equal(parseDemoInput(closed, '1, 2', '').ok, false)
  assert.equal(parseDemoInput(closed, '3, 1, 2', '1').ok, false)
  assert.equal(parseDemoInput(closed, '1,,2', '1').ok, true)
  assert.equal(parseDemoInput(closed, 'true', '1').ok, false)
  assert.equal(parseDemoInput(closed, '1e3', '1').ok, false)
  assert.equal(parseDemoInput(closed, '1 2', '9007199254740992').ok, false)
  const tooMany = Array.from({ length: 65 }, (_, i) => i).join(',')
  assert.equal(parseDemoInput(closed, tooMany, '1').ok, false)
  assert.deepEqual(parseDemoInput(perms, '3, 1, 2', ''), { ok: true, input: { nums: [3, 1, 2] } })
  assert.equal(parseDemoInput(perms, '1, 1', '').ok, false)
  assert.equal(parseDemoInput(perms, '', '').ok, false)
  assert.equal(parseDemoInput(perms, '1 2 3 4 5 6', '').ok, false)
  assert.equal(parseDemoInput(perms, '1, x', '').ok, false)
  assert.equal(parseDemoInput(halfOpen, '1 2 3', '2').ok, true)
})

test('夹具输入文本可还原为可编辑内容', () => {
  assert.deepEqual(inputText(closed), { nums: '1, 3, 5, 7, 9, 11, 13', target: '9' })
  assert.deepEqual(inputText(perms), { nums: '1, 2, 3', target: '' })
})
