'use strict'
const el = id => document.getElementById(id)
const spec = JSON.parse(el('spec').textContent)
const lesson = spec.kind === 'lesson'
const three = spec.kind === 'three', binary = spec.kind === 'binary'
const minLength = three ? 3 : binary ? 1 : 2
let pos = 0, timer = null, steps, values, goal
const node = (name, text) => {
  const item = document.createElement(name)
  item.textContent = text
  return item
}
function button(text, fn) {
  const btn = node('button', text)
  btn.type = 'button'
  btn.addEventListener('click', fn)
  return btn
}
document.title = spec.title + ' · VideoMind'
el('title').textContent = spec.title
el('mode').textContent = lesson ? '分步学习' : '算法演示'
for (const id of ['visual','edit','codeBlock','resultBlock']) el(id).hidden = lesson
for (const id of ['path','practice']) el(id).hidden = !lesson

function references(refs) {
  el('sources').hidden = !refs.length
  el('refs').replaceChildren()
  for (const ref of refs) {
    const detail = document.createElement('details')
    detail.append(node('summary', ref.time + '　原始字幕'), node('p', ref.text))
    if (/^https?:\/\//i.test(ref.url)) {
      const a = node('a', '回看 ' + ref.time + ' ↗')
      a.href = ref.url
      a.target = '_blank'
      a.rel = 'noopener noreferrer'
      detail.append(a)
    }
    el('refs').append(detail)
  }
}
const logic = binary ? [
  'L, R = 0, n - 1', 'while L <= R:', '  M = (L + R) // 2',
  '  if a[M] == target: return M', '  if a[M] < target: L = M + 1',
  '  else: R = M - 1', 'return 未找到'
] : [
  three ? '枚举 i = 0 … n - 3' : '按数值升序排列', three ? '  跳过重复的固定值' : '初始化结果集合',
  three ? '  L, R = i + 1, n - 1' : 'L, R = 0, n - 1',
  three ? '  s = a[i] + a[L] + a[R]' : 's = a[L] + a[R]',
  '  s < target → L 右移', '  s > target → R 左移',
  '  相等 → 记录，内收并去重', '返回所有不重复的组合'
]
function drawArray(step) {
  const cells = el('cells')
  const previous = new Map(Array.from(cells.querySelectorAll('[data-pin] span'),
    label => [label.textContent, label.getBoundingClientRect()]))
  cells.replaceChildren()
  values.forEach((v, i) => {
    const cell = node('div','')
    cell.className = 'cell'
    const labels = Object.keys(step.pins).filter(k => step.pins[k] === i)
    if (labels.length) cell.dataset.pin = labels.length > 1 ? 'both' : labels[0]
    cell.append(node('span',labels.join('/')),node('b',v),node('small',i))
    cells.append(cell)
  })
  if (window.matchMedia('(prefers-reduced-motion: no-preference)').matches) {
    for (const label of cells.querySelectorAll('[data-pin] span')) {
      const old = previous.get(label.textContent)
      if (!old || !label.animate) continue
      const now = label.getBoundingClientRect()
      label.animate([
        {transform: 'translate(' + (old.x-now.x) + 'px,' + (old.y-now.y) + 'px)'},
        {transform: 'translate(0,0)'}
      ], {duration:340,easing:'ease-out'})
    }
  }
  el('equation').textContent = step.equation
  el('code').replaceChildren(...logic.map((line, i) => {
    const li = node('li', line)
    if (i === step.line) {
      li.className = 'active'
      li.setAttribute('aria-current','step')
    }
    return li
  }))
  el('results').replaceChildren(...step.results.map(x=>node('code',x)))
  if (!step.results.length) el('results').textContent = pos === steps.length-1 ? '没有匹配结果' : '尚未找到'
  el('phase').textContent = '升序数组　·　目标 ' + goal
  el('action').textContent = step.title
  el('why').textContent = step.why
  el('options').replaceChildren()
  el('feedback').textContent = ''
  if (pos < steps.length - 1) {
    const predict = button('预测下一步', () => {
      pause()
      const next = steps[pos+1]
      const choices = binary ? ['L 右移','R 左移','返回下标','查找结束'] :
                       ['L 右移','R 左移','记录并内收',...(three?['跳过 i']:[]),'搜索结束']
      const expected = next.action || next.title
      el('options').replaceChildren(...choices.map(choice => button(choice, () => {
        el('feedback').textContent = choice === expected ? '判断正确！下一步：' + next.why : '再想想，试着把下一轮指针位置的值代入。'
      })))
    })
    el('options').append(predict)
  }
}
function drawLesson(step) {
  el('phase').textContent = '按顺序探索，也可以直接选择一个步骤'
  el('action').textContent = step.name
  el('why').textContent = step.state
  Array.from(el('path').children).forEach((li,i) => {
    if (i === pos) li.firstChild.setAttribute('aria-current','step')
    else li.firstChild.removeAttribute('aria-current')
  })
  el('quiz').textContent = step.question
  el('verdict').textContent = ''
  el('choices').replaceChildren(...step.choices.map((label,i) => {
    const btn = button(String.fromCharCode(65+i) + '　' + label, () => {
      pause()
      const right = i === step.correct
      btn.className = right ? 'correct' : 'wrong'
      el('verdict').textContent = right ? '答对了。' + step.why : '再试一次。回看这一步的状态或展开字幕找提示。'
    })
    return btn
  }))
  references([spec.refs[pos]])
}
function render() {
  const step = steps[pos]
  el('count').textContent = (pos+1) + ' / ' + steps.length
  el('seek').max = steps.length-1
  el('seek').value = pos
  el('seek').setAttribute('aria-valuetext','第 ' + (pos+1) + ' 步，共 ' + steps.length + ' 步')
  el('prev').disabled = pos === 0
  el('next').disabled = pos === steps.length - 1
  el('play').disabled = steps.length < 2
  if (lesson) drawLesson(step)
  else drawArray(step)
  if (pos === steps.length-1) pause()
  updatePlayback()
}
function updatePlayback() {
  el('play').textContent = steps.length < 2 ? '已完成' : timer ? 'Ⅱ 暂停' : pos === steps.length-1 ? '▶ 重播' : '▶ 播放'
}
function pause() {
  clearInterval(timer)
  timer = null
  updatePlayback()
}
function jump(i) {
  pause()
  pos = Math.max(0,Math.min(i,steps.length-1))
  render()
}
function toggle() {
  if (steps.length < 2) return
  if (timer) return pause()
  if (pos === steps.length-1) jump(0)
  timer = setInterval(() => {
    if (pos >= steps.length-1) return pause()
    pos++
    render()
  }, Number(el('speed').value))
  updatePlayback()
}
function calculate(nums, target) {
  const run = simulate(spec.kind,nums,target)
  el('cells').replaceChildren()
  steps = run.steps
  values = run.a
  goal = target
  el('lead').textContent = binary ?
    '在升序数组中查找目标，返回排序后的下标。L、R 是边界，M 是中点。' :
    (three ? '固定 i，再用左右指针 L 和 R 寻找另外两个数。' : '从数组两端出发，移动 L 和 R，寻找和等于目标的数对。') +
    '结果按数值去重。'
  jump(0)
}
if (lesson) {
  steps = spec.steps
  el('lead').textContent = '结合视频字幕，逐步学习并回答每一步的问题。'
  steps.forEach((s,i) => {
    const li = node('li','')
    li.append(button(String(i+1).padStart(2,'0') + '　' + s.name,() => jump(i)))
    el('path').append(li)
  })
  render()
} else {
  references(spec.refs)
  el('numbers').value = spec.values.join(', ')
  el('target').value = spec.goal
  el('hint').textContent = '教学示例，可自行替换。输入 ' + minLength + '～16 个整数（−999 到 999），用逗号或空格分隔。下标从 0 开始。'
  calculate(spec.values,spec.goal)
  function invalid(id,msg) {
    el('error').textContent = msg
    el(id).setAttribute('aria-invalid','true')
    el(id).focus()
  }
  el('edit').addEventListener('input', () => {
    pause()
    el('error').textContent = ''
    for (const id of ['numbers','target']) el(id).removeAttribute('aria-invalid')
  })
  el('edit').addEventListener('submit', e => {
    e.preventDefault()
    pause()
    const parts = el('numbers').value.trim().split(/[,，\s]+/)
    if (parts.length < minLength || parts.length > 16 || parts.some(x=> !/^-?\d{1,3}$/.test(x)))
      return invalid('numbers', '请输入 ' + minLength + '～16 个 −999 到 999 的整数。')
    if (!el('target').validity.valid) return invalid('target','目标值应为 −9999 到 9999 的整数。')
    calculate(parts.map(Number), el('target').valueAsNumber)
  })
}
el('play').onclick = toggle
el('reset').onclick = () => jump(0)
el('prev').onclick = () => jump(pos-1)
el('next').onclick = () => jump(pos+1)
el('seek').oninput = e => jump(Number(e.target.value))
el('speed').onchange = () => { if (timer) {pause();toggle()} }
document.addEventListener('visibilitychange', () => { if (document.hidden) pause() })
document.addEventListener('keydown', e => {
  if (e.isComposing || e.ctrlKey || e.altKey || e.metaKey || e.target.matches('input,select,textarea,summary,a')) return
  if (e.key === 'ArrowLeft') jump(pos-1)
  else if (e.key === 'ArrowRight') jump(pos+1)
  else if (e.code === 'Space' && !e.target.closest('button')) toggle()
  else return
  e.preventDefault()
})
