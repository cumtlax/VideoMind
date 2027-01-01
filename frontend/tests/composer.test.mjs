import test from 'node:test'
import assert from 'node:assert/strict'
import { submission } from '../src/composer.ts'

const link = 'https://www.bilibili.com/video/BV178w1z7EHQ?p=57&from=test'
const short = 'https://b23.tv/Ab123'
const file = new File(['test'], 'demo.mp4')
test('中文问题紧跟链接，保留分集参数', () => {
  assert.deepEqual(submission(link + '，老师用的什么工具？'), {
    source: link,
    question: '当前视频，老师用的什么工具？',
  })
  assert.equal(submission('帮我分析这个视频 ' + link).question, '帮我分析这个视频')
})
test('英文句末标点和 b23 短链', () => {
  for (const url of [short, 'https://m.bilibili.com/video/BV178w1z7EHQ']) {
    assert.equal(submission('Summarize ' + url + '.').source, url)
  }
})
test('只发链接或文件时不生成默认问题', () => {
  for (const url of [link, short]) {
    assert.deepEqual(submission(url), { source: url, question: '' })
  }
  assert.deepEqual(submission(link + '。'), { source: link, question: '' })
  assert.deepEqual(submission('', file), { source: file, question: '' })
  assert.deepEqual(submission('  ', file), { source: file, question: '' })
})
test('文件可带问题，明确要求概括时仍提交问题', () => {
  assert.deepEqual(submission('讲了什么？', file), { source: file, question: '讲了什么？' })
  assert.deepEqual(submission('请概括这个视频', file), { source: file, question: '请概括这个视频' })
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

test('短链和不支持的直链不能吞掉用户问题', () => {
  assert.equal(submission(short + ' 讲了什么').source, short)
  assert.throws(() => submission('https://example.org/movie.mp4 讲了什么'), /本地视频上传/)
  assert.throws(() => submission('https://example.org/movie.mp4', file), /本地视频上传/)
})
test('非 B 站视频链接提示仅支持 B 站或本地上传', () => {
  for (const url of ['https://www.youtube.com/watch?v=oBt53YbR9Kk', 'https://youtu.be/oBt53YbR9Kk', 'https://www.douyin.com/video/123']) {
    assert.throws(() => submission(url), /B 站单视频链接或本地视频上传/)
  }
  assert.deepEqual(submission('对照 https://www.youtube.com/watch?v=oBt53YbR9Kk 的讲解'), {
    source: undefined,
    question: '对照 https://www.youtube.com/watch?v=oBt53YbR9Kk 的讲解',
  })
})
