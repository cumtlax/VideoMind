// 预计算可回放的状态。结果按数值去重，保留每次比较时的指针位置。
function simulate(kind, input, goal) {
  const a = [...input].sort((x, y) => x - y)
  const steps = [], results = []
  function record(pins, title, equation, why, line, action) {
    steps.push({ pins, title, equation, why, line, action, results: results.slice() })
  }
  const show = n => n < 0 ? '(' + n + ')' : String(n)
  if (kind === 'binary') {
    let L = 0, R = a.length - 1
    while (L <= R) {
      const M = Math.floor((L + R) / 2)
      const eq = 'a[' + M + '] = ' + a[M]
      if (a[M] === goal) {
        results.push('下标 ' + M)
        record({L,M,R}, '找到目标', eq + ' = ' + goal, '中点的值等于目标，返回排序后的下标。', 3, '返回下标')
        return {a,steps}
      }
      if (a[M] < goal) {
        record({L,M,R}, '排除左半段', eq + ' < ' + goal,
          '中点及其左边都太小。下一步把 L 移到 ' + (M+1) + '。', 4, 'L 右移')
        L = M + 1
      } else {
        record({L,M,R}, '排除右半段', eq + ' > ' + goal,
          '中点及其右边都太大。下一步把 R 移到 ' + (M-1) + '。', 5, 'R 左移')
        R = M - 1
      }
    }
    record({}, '查找结束', 'L > R', '搜索区间已空，数组里没有目标值。', 6)
    return {a,steps}
  }
  const three = kind === 'three'
  const passes = three ? a.length-2 : 1
  for (let i = 0; i < passes; i++) {
    if (three && i > 0 && a[i] === a[i-1]) {
      record({i}, '跳过重复值', 'a[' + i + '] = ' + a[i],
        '这个固定值已经搜索过，再搜一遍会得到重复组合。', 1, '跳过 i')
      continue
    }
    let L = three ? i+1 : 0, R = a.length-1
    while (L < R) {
      const pins = three ? {i,L,R} : {L,R}
      const nums = three ? [a[i], a[L], a[R]] : [a[L], a[R]]
      const sum = nums.reduce((x,y) => x+y, 0)
      const eq = nums.map(show).join(' + ') + ' = ' + sum
      if (sum < goal) {
        record(pins, '和偏小，左指针右移', eq + ' < ' + goal,
          '右端已是当前范围的最大值。保留 ' + a[L] + ' 也无法达到目标，可以排除这个左端点。', 4, 'L 右移')
        L++
      } else if (sum > goal) {
        record(pins, '和偏大，右指针左移', eq + ' > ' + goal,
          '左端已是当前范围的最小值。保留 ' + a[R] + ' 仍超过目标，可以排除这个右端点。', 5, 'R 左移')
        R--
      } else {
        results.push('[' + nums.join(', ') + ']')
        record(pins, '找到一组解', eq,
          '记录这组数，再向中间移动两个指针，跳过与当前端点相同的值。', 6, '记录并内收')
        const left = a[L], right = a[R]
        while (L < R && a[L] === left) L++
        while (L < R && a[R] === right) R--
      }
    }
  }
  record({}, '搜索结束', '共 ' + results.length + ' 组解',
    results.length ? '所有候选范围已处理完毕，结果按数值去重。' : '没有满足条件的组合。换一组数或目标值再试试。', 7)
  return {a,steps}
}
