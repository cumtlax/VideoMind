import { isSchemaV2 } from '../src/visualization/types.ts'
import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { approachPoints, clampStep, stepLabel, variableRows } from '../src/visualization/trace.ts'

test('思路按要点显示，保留区间、数组和公式', () => {
  assert.deepEqual(approachPoints('建集合；寻找起点；向右扩展。'), ['建集合', '寻找起点', '向右扩展。'])
  assert.deepEqual(approachPoints('1. 初始化\n2. 处理 [1，2]。返回结果。'), ['初始化', '处理 [1，2]。', '返回结果。'])
  const line = '节点值必须严格位于区间内，左子树区间改为 (low, 节点值)，右子树改为 (节点值, high)，空节点返回 true'
  assert.deepEqual(approachPoints(line), [line])
})

const trace = JSON.parse(readFileSync(new URL('../../agent/tests/fixtures/visualization/cycle.json', import.meta.url)))

test('轨迹满足 v2 协议且步数与帧一致', () => {
  assert.ok(isSchemaV2(trace))
  assert.equal(trace.schema_version, 2)
  assert.equal(trace.total_steps, trace.frames.length - 1)
  for (const [i, frame] of trace.frames.entries()) assert.equal(frame.index, i)
  assert.equal(isSchemaV2({ ...trace, schema_version: 1 }), false)
  assert.equal(isSchemaV2({ ...trace, frames: [] }), false)
  assert.equal(isSchemaV2(null), false)
})

test('步数与标签边界一致', () => {
  assert.equal(clampStep(trace, -5), 0)
  assert.equal(clampStep(trace, 999), trace.total_steps)
  assert.equal(clampStep(trace, Number.NaN), 0)
  assert.equal(stepLabel(0), '初始状态')
  assert.equal(stepLabel(3), '第 3 步')
})

test('当前帧展示变量，越界时没有变量', () => {
  assert.equal(variableRows(trace, 1).find(r => r.name === 'slow').after, '1')
  assert.deepEqual(variableRows(trace, -1), [])
})

test('结构化变量保留对象内容和数组顺序', () => {
  const frames = [{ variables: { view: [{ key: 4 }, 1, false] } }]
  assert.equal(variableRows({ frames }, 0)[0].after, '[{"key":4}, 1, false]')
})

test('环形链表 II 的生成轨迹按实际边逐轮移动，重置后找到入口', () => {
  assert.ok(isSchemaV2(trace))
  assert.equal(trace.variant, 'graph')
  const next = [1, 2, 3, 1]
  let slow = 0, fast = 0
  const positions = [[slow, fast]]
  do {
    slow = next[slow]
    fast = next[next[fast]]
    positions.push([slow, fast])
  } while (slow !== fast)
  slow = 0
  positions.push([slow, fast])
  while (slow !== fast) {
    slow = next[slow]
    fast = next[fast]
    positions.push([slow, fast])
  }
  positions.push([slow, fast])
  assert.deepEqual(trace.frames.map(f => [f.variables.slow, f.variables.fast]), positions)
  assert.equal(slow, 1)
  assert.equal(clampStep(trace, 500), positions.length - 1)
  assert.equal(variableRows(trace, 2).find(r => r.name === 'fast').after, '1')
})

test('每一步都有指针和有效伪代码定位', () => {
  const { lines, text } = trace.code
  for (const frame of trace.frames) {
    assert.deepEqual(frame.graph.pointers.map(p => p.name), ['slow', 'fast'])
    assert.ok(text.split('\n')[lines[frame.line_id] - 1].trim())
  }
})
