// Only the WASM guest sees generated source. No host callbacks, modules, DOM or I/O.
import {readFileSync} from 'node:fs'
import {QuickJS, Intrinsics} from 'quickjs-wasi'

// Serialized into the guest. The queue contains real parents only, while null consumes a slot.
function binaryTree(input) {
  if (Array.isArray(input?.root)) input = input.root
  if (!Array.isArray(input)) throw Error('expected level-order array')
  const nodes = [], edges = []
  function read(i) {
    if (i >= input.length || input[i] === null) return null
    const node = { id: 'n' + i, val: input[i], left: null, right: null, state: 'default', note: '' }
    nodes.push(node)
    return node
  }
  const root = read(0)
  let i = 1
  for (const parent of nodes) {
    for (const slot of ['left', 'right']) {
      const child = parent[slot] = read(i++)
      if (child) edges.push({ from: parent.id, to: child.id, slot })
    }
  }
  if (input.slice(i).some(v => v !== null)) throw Error('orphan node in level-order array')
  function view(current = null) {
    const id = current?.id ?? current
    return { layout: 'tree', edges, nodes: nodes.map(n => ({
      id: n.id, label: String(n.val), note: n.note,
      state: n.id === id && n.state === 'default' ? 'active' : n.state
    })) }
  }
  return {root, nodes, edges, view}
}

const wasm = await WebAssembly.compile(readFileSync(new URL(import.meta.resolve('quickjs-wasi/quickjs.wasm'))))
const jobs = JSON.parse(readFileSync(0, 'utf8'))
const outputs = []
for (const {program, input} of jobs) {
  const deadline = performance.now() + 180
  const vm = await QuickJS.create({
    wasm, memoryLimit: 12 * 1024 * 1024, maxStackSize: 192 * 1024,
    intrinsics: Intrinsics.EVAL | Intrinsics.JSON | Intrinsics.MAP_SET | Intrinsics.REGEXP,
    interruptHandler: () => performance.now() > deadline
  })
  try {
    const source = `"use strict";
    (() => {
      ${binaryTree.toString()}
      const frames = [], encode = JSON.stringify
      function emit(line, description, scene = {}) {
        if (frames.length >= 512) throw Error("too many steps")
        frames.push(encode({...scene, line, description}))
      }
      const run = (${program}\n)
      const result = run(JSON.parse(${JSON.stringify(JSON.stringify(input))}), emit)
      return encode({result,frames: frames.map(s => JSON.parse(s))})
    })()`
    const value = vm.evalCode(source)
    if (!value.isString) throw Error('invalid output')
    const text = value.toString()
    if (text.length > 360000) throw Error('output too large')
    outputs.push(text)
  } catch (e) {
    process.stderr.write(String(e.message).slice(0, 180))
    process.exitCode = 1
    break
  } finally {
    vm.dispose()
  }
}
if (!process.exitCode) process.stdout.write('['+outputs.join(',')+']')
