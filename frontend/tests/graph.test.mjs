import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { fitText, layoutGraph, textWidth, wrapText } from '../src/visualization/graph.ts'

const fixture = JSON.parse(readFileSync(new URL('../../agent/tests/fixtures/visualization/tree.json', import.meta.url)))
const frames = fixture.frames
const graphAt = (i) => frames[i].graph

test('短标签的兄弟节点仍给两行状态说明预留空间', () => {
  const diagram = { ...graphAt(1), nodes: graphAt(1).nodes.map(n => ({ ...n, label: '1' })) }
  const [, left, right] = layoutGraph(diagram).nodes
  assert.ok(right.x - left.x >= 122)
})

test('同一棵树的高亮变化不改变节点位置', () => {
  for (const i of [0, 1, 2, 3, 4]) {
    const graph = graphAt(i)
    const first = layoutGraph(graph)
    const second = layoutGraph(JSON.parse(JSON.stringify(graph)))
    assert.deepEqual(first.nodes.map(n => [n.id, n.x, n.y, n.width]), second.nodes.map(n => [n.id, n.x, n.y, n.width]))
  }
  assert.equal(graphAt(4).nodes.length, 3)
})

test('二叉树按左右槽布局，中序数组不会压扁父子关系', () => {
  const { nodes, edges, layout } = layoutGraph(graphAt(1))
  assert.equal(layout, 'tree')
  const byId = Object.fromEntries(nodes.map(n => [n.id, n]))
  assert.equal(byId.n0.label, '节点 2')
  assert.ok(byId.n1.x < byId.n0.x, '左孩子应在根左侧')
  assert.ok(byId.n2.x > byId.n0.x, '右孩子应在根右侧')
  assert.ok(byId.n1.y > byId.n0.y && byId.n2.y === byId.n1.y)
  assert.equal(byId.n1.state, 'active')
  assert.equal(byId.n2.state, 'default')
  assert.ok(byId.n1.width >= 44)
  const left = edges.find(e => e.to === 'n1')
  const right = edges.find(e => e.to === 'n2')
  assert.equal(left.slot, 'left')
  assert.equal(right.slot, 'right')
  assert.equal(left.state, 'active')
  assert.ok(left.labelX < byId.n0.x && right.labelX > byId.n0.x)
  assert.match(left.path, /^M [\d.-]+ [\d.-]+ L [\d.-]+ [\d.-]+$/)
  assert.match(left.arrow, /^[\d.-]+,[\d.-]+ [\d.-]+,[\d.-]+ [\d.-]+,[\d.-]+$/)
})

test('单右孩子保持在右侧，单左孩子保持在左侧', () => {
  const right = layoutGraph({ layout: 'tree', nodes: [{ id: 'r', label: '2' }, { id: 'c', label: '3' }], edges: [{ from: 'r', to: 'c', slot: 'right' }] })
  assert.ok(right.nodes[1].x > right.nodes[0].x)
  const left = layoutGraph({ layout: 'tree', nodes: [{ id: 'r', label: '2' }, { id: 'c', label: '1' }], edges: [{ from: 'r', to: 'c', slot: 'left' }] })
  assert.ok(left.nodes[1].x < left.nodes[0].x)
})

test('空树返回空画布且不报错', () => {
  const result = layoutGraph({ layout: 'tree', nodes: [], edges: [] })
  assert.equal(result.empty, true)
  assert.equal(result.nodes.length, 0)
  assert.ok(result.width >= 320 && result.height >= 170)
  assert.equal(layoutGraph({ layout: 'linear', nodes: [], edges: [] }).empty, true)
})

test('线性表环与自环走回边曲线，不递归', () => {
  const result = layoutGraph({
    layout: 'linear',
    nodes: [{ id: 'a', label: '3' }, { id: 'b', label: '2' }, { id: 'c', label: '0' }, { id: 'd', label: '-4' }],
    edges: [{ from: 'a', to: 'b' }, { from: 'b', to: 'c' }, { from: 'c', to: 'd' }, { from: 'd', to: 'b', label: '回连' }],
  })
  assert.equal(new Set(result.nodes.map(n => n.y)).size, 1)
  const back = result.edges.find(e => e.to === 'b' && e.from === 'd')
  assert.equal(back.back, true)
  assert.equal(back.dashed, true)
  assert.match(back.path, / Q /)
  const self = layoutGraph({ layout: 'linear', nodes: [{ id: 'x', label: '1' }], edges: [{ from: 'x', to: 'x' }] })
  assert.equal(self.edges[0].back, false)
  assert.match(self.edges[0].path, / C /)
})

test('一般有向图可有环和多分量且坐标有限', () => {
  const result = layoutGraph({
    layout: 'network',
    nodes: [{ id: 'a', label: 'A' }, { id: 'b', label: 'B' }, { id: 'c', label: 'C' }],
    edges: [{ from: 'a', to: 'b' }, { from: 'b', to: 'a' }, { from: 'c', to: 'a' }],
  })
  assert.equal(result.nodes.length, 3)
  for (const node of result.nodes) assert.ok(Number.isFinite(node.x) && Number.isFinite(node.y))
  assert.ok(result.width > 0 && result.height > 0)
})

test('指针显示在节点上方并错开，非法状态归为默认', () => {
  const result = layoutGraph({
    layout: 'tree',
    nodes: [{ id: 'r', label: '2', state: 'busy' }, { id: 'l', label: '1' }],
    edges: [{ from: 'r', to: 'l', slot: 'left' }],
    pointers: [{ name: 'prev', node: 'l' }, { name: 'cur', node: 'l' }, { name: 'ghost', node: 'x' }],
  })
  assert.equal(result.nodes[0].state, 'default')
  assert.equal(result.pointers.length, 2)
  const node = result.nodes.find(n => n.id === 'l')
  assert.ok(result.pointers.every(p => p.y < node.y - node.height / 2))
  assert.notEqual(result.pointers[0].x, result.pointers[1].x)
})

test('超长标签裁剪并限制节点宽度，悬空边被忽略', () => {
  const long = '这是一个特别特别长的节点标签文本用于测试裁剪效果'
  const result = layoutGraph({
    layout: 'tree',
    nodes: [{ id: 'r', label: long }, { id: 'a', label: '1' }],
    edges: [{ from: 'r', to: 'missing' }],
  })
  assert.equal(result.nodes[0].width, 150)
  assert.equal(result.edges.length, 0)
  const clipped = fitText(long, result.nodes[0].width - 16)
  assert.ok(clipped.endsWith('…'))
  assert.ok(textWidth(clipped) <= result.nodes[0].width - 16)
  assert.equal(fitText('节点 2', 80), '节点 2')
})

test('节点说明按宽度折成两行，优先在空格断开，超长才裁剪', () => {
  assert.deepEqual(wrapText('当前 · 区间 (-∞, +∞)', 112, 11, 2), ['当前 · 区间', '(-∞, +∞)'])
  assert.deepEqual(wrapText('完成 · 返回 [1,1]', 112, 11, 2), ['完成 · 返回 [1,1]'])
  const two = wrapText('错误 · 越界：2 不在 (-∞, 2) 内', 88, 11, 2)
  assert.equal(two.length, 2)
  assert.ok(two.every(line => textWidth(line, 11) <= 88))
  assert.ok(two[1].startsWith('不在'), '括号内容不拆开')
  assert.equal(two.join(' ').replace(/\s+/g, ''), '错误·越界：2不在(-∞,2)内')
  const long = wrapText('错误 · 这是一个非常非常长的说明文字，一行放不下也折不完', 80, 11, 2)
  assert.equal(long.length, 2)
  assert.ok(long[1].endsWith('…'))
  assert.deepEqual(wrapText('', 80, 11, 2), [])
})
