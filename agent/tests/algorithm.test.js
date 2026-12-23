// 在仓库根目录运行 node --test agent/tests/algorithm.test.js
const test = require('node:test')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const vm = require('node:vm')
const path = require('node:path')
const code = fs.readFileSync(path.join(__dirname,'../src/videomind/generation/templates/algorithm.js'), 'utf8')
const simulate = vm.runInNewContext(code + '\nsimulate')

test('compare every step trace against exhaustive sums and binary lookup', () => {
  for (let n = 1; n <= 12; n++) {
    for (let seed = 0; seed < 32; seed++) {
      const input = Array.from({length:n}, (_,i) => ((seed*7+i*i*5+i*seed)%13)-6)
      const a = [...input].sort((x,y)=>x-y)
      const goal = seed%11-5
      const binary = simulate('binary', input, goal).steps.at(-1)
      if (a.includes(goal)) assert.equal(a[binary.pins.M], goal)
      else assert.equal(binary.results.length, 0)
      for (const kind of ['two', 'three']) {
        if (n < (kind === 'two' ? 2 : 3)) continue
        const expected = new Set()
        for (let i=0; i<n; i++) for (let j=i+1; j<n; j++) {
          if (kind === 'two' && a[i]+a[j] === goal) expected.add('['+[a[i],a[j]].join(', ')+']')
          if (kind === 'three') for (let k=j+1; k<n; k++) {
            if (a[i]+a[j]+a[k] === goal) expected.add('['+[a[i],a[j],a[k]].join(', ')+']')
          }
        }
        const { steps } = simulate(kind,input,goal)
        assert.deepEqual(Array.from(steps.at(-1).results).sort(), [...expected].sort())
        for (const {pins} of steps) {
          if ('L' in pins) assert.ok(pins.L < pins.R && pins.R < n)
          if ('i' in pins && 'L' in pins) assert.ok(pins.i < pins.L)
        }
      }
    }
  }
})
