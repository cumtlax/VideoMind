export type Visualization = {
  kind: 'sliding_window' | 'binary_search' | 'bubble_sort' | 'flow'
  title: string
  values: number[]
  target: number | null
  steps: { label: string; detail: string }[]
}

export type Frame = {
  label: string
  detail: string
  stats: string[]
  left: number
  right: number
  mid?: number
  order?: number[]
  fixed?: number
}

// 只存输入，逐步重建每一帧。回放和拖动进度条共用同一份快照。
function slidingWindow(a: number[], target: number) {
  const frames: Frame[] = []
  let left = 0, sum = 0
  let best: [number, number] | undefined
  const length = () => best ? best[1] - best[0] + 1 : Infinity
  function capture(right: number, label: string) {
    const hit = sum >= target
    const improved = hit && right - left + 1 < length()
    if (improved) best = [left, right]
    const detail = hit
      ? (improved ? '刷新最短记录。' : '已达到目标。') + '尝试移出左端的 ' + a[left] + '，看能否再短一点。'
      : right < a.length - 1
        ? '窗口和不足 ' + target + '，下一步向右加入 ' + a[right + 1] + '。'
        : '已到数组末尾。继续收缩只会让和更小，搜索结束。'
    frames.push({
      left, right, label, detail,
      stats: ['窗口和 ' + sum + (hit ? ' ≥ ' : ' < ') + target, '长度 ' + (right - left + 1),
        '最短 ' + (best ? length() : '暂无')],
    })
  }
  for (let right = 0; right < a.length; right++) {
    sum += a[right]
    capture(right, right ? '扩大窗口 · 加入 ' + a[right] : '从第一个数开始')
    while (sum >= target) {
      const removed = a[left++]
      sum -= removed
      capture(right, '缩小窗口 · 移出 ' + removed)
    }
  }
  if (best) {
    const [start, end] = best
    const result = a.slice(start, end + 1)
    const total = result.reduce((n, v) => n + v, 0)
    frames.push({
      left: start, right: end, label: '最短长度为 ' + length(),
      detail: '回看最短窗口 [' + result.join(', ') + ']，元素和为 ' + total + '，满足目标。',
      stats: ['窗口和 ' + total + ' ≥ ' + target, '长度 ' + length(), '最短 ' + length()],
    })
  } else {
    frames.push({ left: 0, right: a.length - 1, label: '没有满足条件的窗口',
      detail: '所有数相加仍小于 ' + target + '，返回 0。', stats: ['总和 ' + sum, '结果 0'] })
  }
  return frames
}

function binarySearch(a: number[], target: number) {
  const frames: Frame[] = []
  let left = 0, right = a.length - 1
  while (left <= right) {
    const mid = Math.floor((left + right) / 2)
    const value = a[mid]
    const hit = value === target
    frames.push({
      left, right, mid, label: hit ? '找到目标 · 下标 ' + mid : '检查中点 · 下标 ' + mid,
      detail: hit ? '中点的值等于 ' + target + '，查找结束。'
        : value < target ? value + ' 小于目标，排除中点及左侧，L 移到 ' + (mid + 1) + '。'
          : value + ' 大于目标，排除中点及右侧，R 移到 ' + (mid - 1) + '。',
      stats: ['目标 ' + target, '中点值 ' + value, '区间长度 ' + (right - left + 1)],
    })
    if (hit) return frames
    if (value < target) left = mid + 1
    else right = mid - 1
  }
  frames.push({ left, right, label: '未找到目标', detail: '左右边界已交错，查找区间为空。',
    stats: ['目标 ' + target, '结果 −1'] })
  return frames
}

function bubbleSort(a: number[]) {
  const frames: Frame[] = []
  // 使用原下标作为图元标识，让相同数值也能各自移动。
  const order = a.map((_, i) => i)
  let swaps = 0
  for (let end = a.length - 1; end > 0; end--) {
    const pass = a.length - end
    const start = swaps
    for (let i = 0; i < end; i++) {
      const x = a[order[i]], y = a[order[i + 1]]
      const push = (label: string, detail: string) => frames.push({
        left: i, right: i + 1, label, detail, order: [...order], fixed: end + 1,
        stats: ['第 ' + pass + ' 轮', '交换 ' + swaps + ' 次', '已归位 ' + (pass - 1) + ' 个'],
      })
      push('比较相邻元素', x > y ? x + ' > ' + y + '，需要交换位置。' : x + ' ≤ ' + y + '，顺序正确，保持不变。')
      if (x > y) {
        ;[order[i], order[i + 1]] = [order[i + 1], order[i]]
        swaps++
        push('交换位置', '较大的 ' + x + ' 右移一格。' + (i + 1 === end ? '本轮最大值已归位。' : ''))
      }
    }
    if (start === swaps) break
  }
  frames.push({ left: 0, right: -1, fixed: 0, order, label: '升序排列完成',
    detail: '相邻元素均满足左边不大于右边。', stats: ['交换 ' + swaps + ' 次', '已归位 ' + a.length + ' 个'] })
  return frames
}

export function framesFor(spec: Visualization): Frame[] {
  switch (spec.kind) {
    case 'sliding_window': return slidingWindow(spec.values, spec.target!)
    case 'binary_search': return binarySearch(spec.values, spec.target!)
    case 'bubble_sort': return bubbleSort(spec.values)
    case 'flow': return spec.steps.map(step => ({ ...step, left: 0, right: -1, stats: [] }))
  }
}
