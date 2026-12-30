import MarkdownIt from 'markdown-it'

// 消息可能含有字幕或网页里的文字。只渲染 Markdown，不执行 HTML，也不加载远程图片。
const md = new MarkdownIt({ html: false, breaks: true })
md.validateLink = (url) => /^https?:\/\//i.test(url)
md.renderer.rules.image = (tokens, i) => md.utils.escapeHtml(tokens[i].content)
md.renderer.rules.link_open = (tokens, i, options, _env, renderer) => {
  tokens[i].attrSet('target', '_blank')
  tokens[i].attrSet('rel', 'noopener noreferrer')
  return renderer.renderToken(tokens, i, options)
}

// 旧版完整摘要固定为标题、连续正文和时间行。只处理这种结构，不重排短答或代码。
function legacySummary(source: string) {
  return source.split(/\r?\n\r?\n/).map((block) => {
    const lines = block.split(/\r?\n/)
    if (lines.length !== 3 || !lines[0] || !lines[1] || lines[0].startsWith('#')) return block
    const marks = /^(关键时间点|Key timestamps)\s+(\d+:\d\d:\d\d(?: · \d+:\d\d:\d\d)*)$/.exec(lines[2])
    if (!marks) return block
    const [lead, ...rest] = lines[1].split(/(?<=。)(?![”」』])|(?<=[.!?])\s+(?=[A-Z])/u)
    const body = rest.length > 1 ? rest.map((s) => '- ' + s).join('\n') : rest[0]
    const times = marks[2].split(' · ').map((t) => '`' + t + '`').join(' · ')
    return ['## ' + lines[0], lead, body, '> **' + marks[1] + '**  ' + times].filter(Boolean).join('\n\n')
  }).join('\n\n')
}

// 后端多条结论按行拼接，模型不一定主动写列表。连续 3 行以上、无 Markdown 标记的纯文本按列表展示。
function plainLines(source: string) {
  if (!source || source.includes('`')) return source
  const lines = source.split(/\r?\n/)
  if (lines.length < 3 || lines.some((line) => !line.trim())) return source
  if (lines.some((line) => /^\s*(?:#{1,6}\s|[-*+]\s|\d+[.)]\s|>|\||```)/.test(line))) return source
  return lines.map((line) => '- ' + line.trim()).join('\n')
}

export function renderMarkdown(source: string, summary = false) {
  return md.render(summary ? legacySummary(source) : plainLines(source))
}
