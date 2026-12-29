import assert from 'node:assert/strict'
import test from 'node:test'
import { framesFor } from '../src/visualization.ts'

test('滑动窗口回看最短区间，录制的每一步都匹配原数组', () => {
  const values = [2, 3, 1, 2, 4, 3]
  const frames = framesFor({ kind: 'sliding_window', target: 7, values })
  assert.equal(frames.at(-1).left, 4)
  assert.equal(frames.at(-1).right, 5)
  assert.equal(frames.at(-1).label, '最短长度为 2')
  for (const { left, right, stats } of frames) {
    const sum = values.slice(left, right + 1).reduce((a, b) => a + b, 0)
    assert.equal(stats[0], '窗口和 ' + sum + (sum >= 7 ? ' ≥ 7' : ' < 7'))
  }
})

test('小数组逐项对照暴力枚举，包含空窗口、单元素和无解', () => {
  for (let n = 1; n <= 5; n++) {
    for (let bits = 0; bits < 2 ** n; bits++) {
      const values = Array.from({ length: n }, (_, i) => bits & (1 << i) ? 3 : 1)
      for (let target = 1; target <= 16; target++) {
        let best = Infinity
        for (let start = 0; start < n; start++) {
          let sum = 0
          for (let end = start; end < n; end++) {
            sum += values[end]
            if (sum >= target) best = Math.min(best, end - start + 1)
          }
        }
        const last = framesFor({ kind: 'sliding_window', values, target }).at(-1)
        if (best === Infinity) assert.equal(last.stats.at(-1), '结果 0')
        else assert.equal(last.right - last.left + 1, best)
      }
    }
  }
})

test('二分查找区间严格缩小，处理重复值和未命中', () => {
  const values = [-9, -2, 0, 0, 1, 6, 9]
  for (const target of [-10, -9, -2, 0, 1, 2, 9, 10]) {
    const frames = framesFor({ kind: 'binary_search', values, target })
    let previous = Infinity
    for (const f of frames) {
      assert.ok(f.right - f.left < previous)
      previous = f.right - f.left
    }
    const last = frames.at(-1)
    if (values.includes(target)) assert.equal(values[last.mid], target)
    else assert.ok(last.left > last.right)
  }
})

test('冒泡排序稳定，时间轴可重复计算且不修改输入', () => {
  for (const values of [[3, 1, 3, -5], [6, 5, 4, 3, 2, 1], [1, 2], [1]]) {
    const spec = { kind: 'bubble_sort', values: Object.freeze(values) }
    const frames = framesFor(spec)
    assert.deepEqual(frames.at(-1).order, values.map((_, i) => i).sort((i, j) => values[i] - values[j]))
    assert.deepEqual(frames, framesFor(spec))
    assert.deepEqual(frames[0].order, values.map((_, i) => i))
  }
})

test('通用流程保留步骤顺序与文字', () => {
  const steps = [{ label: '发送', detail: 'SYN' }, { label: '接收', detail: 'SYN + ACK' }]
  assert.deepEqual(framesFor({ kind: 'flow', steps }).map(({ label, detail }) => ({ label, detail })), steps)
})
