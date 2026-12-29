import test from 'node:test'
import assert from 'node:assert/strict'
import { submission } from '../src/composer.ts'

const link = 'https://www.bilibili.com/video/BV178w1z7EHQ?p=57&from=test'
const file = new File(['test'], 'demo.mp4')
test('中文问题紧跟链接，保留分集参数', () => {
  assert.deepEqual(submission(link + '，老师用的什么工具？'), {
    source: link,
    question: '当前视频，老师用的什么工具？',
  })
  assert.equal(submission('帮我分析这个视频 ' + link).question, '帮我分析这个视频')
})
test('英文句末标点和抖音链接', () => {
  for (const url of ['https://youtu.be/oBt53YbR9Kk', 'https://www.douyin.com/jingxuan?modal_id=123']) {
    assert.equal(submission('Summarize ' + url + '.').source, url)
  }
})
test('纯链接和纯附件默认概括，文件可带问题', () => {
  assert.match(submission(link).question, /概括/)
  assert.match(submission('', file).question, /概括/)
  assert.deepEqual(submission('讲了什么？', file), { source: file, question: '讲了什么？' })
})
test('普通提问和非视频参考资料保持原文', () => {
  for (const question of ['？', '继续', '对照 https://example.com 看看']) {
    assert.deepEqual(submission(question), { source: undefined, question })
  }
})
test('多个视频提示分开发送', () => {
  assert.throws(() => submission(link, file), /一个视频/)
  assert.throws(() => submission(link + ' ' + link), /一个视频/)
})
