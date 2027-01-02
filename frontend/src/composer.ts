// 这里只拆分输入。平台、链接和文件内容由后端验证。
export function submission(text: string, file?: File) {
  text = text.replace(/(^|[\s（(【《，。：、\p{Script=Han}])((?:(?:www|m)\.)?bilibili\.com\/video\/|b23\.tv\/)/giu, '$1https://$2')
  const links = Array.from(
    text.matchAll(/https?:\/\/[^\s<>"“”‘’《》【】（）。，、；！？：\p{Script=Han}]+/giu),
    (m) => m[0].replace(/[.,!?;:)\]']+$/, ''),
  )
  const videos = links.filter((link) =>
    /^https?:\/\/(?:[\w-]+\.)*(?:bilibili\.com|b23\.tv)(?:[/?#]|$)/i.test(link),
  )
  if (videos.length + Number(!!file) > 1) throw new Error('请每次发送一个视频，发送后可继续添加。')
  const link = videos[0]
  if (!link && (links.length === 1 && text === links[0] || links.some(url => /\.(mp4|mkv|mov|webm|avi|m4v|mts|ts)(?:[?#]|$)/i.test(url))))
    throw new Error('网页仅支持 B 站单视频链接或本地视频上传，其他链接请作为普通文字发送。')
  if (!link && !file) return { source: undefined, question: text }
  const rest = link ? text.replace(link, '').trim() : text.trim()
  if (!rest || /^[\s，。！？,.!?：:]+$/.test(rest)) return { source: file || link, question: '' }
  const question = link ? text.replace(link, '当前视频').replace(/这个视频\s*当前视频/g, '这个视频') : text
  return { source: file || link, question }
}
