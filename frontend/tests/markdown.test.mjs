import test from 'node:test'
import assert from 'node:assert/strict'
import { renderMarkdown } from '../src/markdown.ts'

test('新摘要保留导语、要点、关键时间点和多视频标题', () => {
  const text = '## 滑动窗口\n\n用双指针。\n\n- 移动右端点。\n- 收缩左端点。\n\n> **关键时间点**  `00:01:30`'
  const html = renderMarkdown(text + '\n\n## 第二段\n\n其他内容。', true)
  assert.match(html, /<h2>滑动窗口<\/h2>\s*<p>用双指针。<\/p>/)
  assert.equal(html.match(/<h2>/g).length, 2)
  assert.equal(html.match(/<li>/g).length, 2)
  assert.match(html, /<strong>关键时间点<\/strong>\s*<code>00:01:30<\/code>/)
})

test('只将旧版完整摘要分段，保留短答、普通消息及英文小数', () => {
  const text = '滑动窗口\n从暴力枚举入手。利用单调性。移动指针。\n关键时间点  00:00:00 · 00:02:35'
  const html = renderMarkdown(text, true)
  assert.match(html, /<h2>滑动窗口<\/h2>/)
  assert.match(html, /<li>利用单调性。<\/li>/)
  assert.match(html, /<code>00:02:35<\/code>/)
  assert.doesNotMatch(renderMarkdown(text), /<h2>/)
  assert.equal(renderMarkdown('只用一句话。', true).trim(), '<p>只用一句话。</p>')
  const english = 'Course\nVersion 3.5. Use the example. Try it.\nKey timestamps  00:00:10'
  assert.match(renderMarkdown(english, true), /<p>Version 3\.5\.<\/p>/)
})

test('表格和代码块保留结构，代码内标签按原文显示', () => {
  const html = renderMarkdown('|名称|值|\n|---|---|\n|时间|O(n)|\n\n```html\n<h1>Title</h1>\n```')
  assert.match(html, /<td>O\(n\)<\/td>/)
  assert.match(html, /<pre><code class="language-html">&lt;h1&gt;Title&lt;\/h1&gt;/)
})

test('禁用原始 HTML 和外部图片，普通网页链接可以打开', () => {
  const html = renderMarkdown('<img src="x"> ![封面](https://example.com/a.jpg) [网页](https://example.com)')
  assert.doesNotMatch(html, /<img|a\.jpg/)
  assert.match(html, /&lt;img/)
  assert.match(html, /href="https:\/\/example.com" target="_blank" rel="noopener noreferrer"/)
})

test('多行纯文本自动按列表展示，单行和已有 Markdown 不受影响', () => {
  const lines = '第一句结论。\n第二句说明。\n第三句补充。'
  const html = renderMarkdown(lines)
  assert.match(html, /<ul>\s*<li>第一句结论。<\/li>/)
  assert.equal(html.match(/<li>/g).length, 3)
  assert.doesNotMatch(renderMarkdown('只用一句话。'), /<li>/)
  assert.match(renderMarkdown('- 已有列表\n- 第二项'), /<li>已有列表<\/li>/)
  assert.doesNotMatch(renderMarkdown('第一段\n\n第二段\n\n第三段'), /<ul>/)
})
