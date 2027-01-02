// Never mount model markup in the application DOM. Only the host controls time.
export function sceneDocument(html: string): string {
  if (html.length > 48000 || /<!|<\?|xmlns/i.test(html)) return ''
  const doc = new DOMParser().parseFromString(html, 'application/xml')
  if (doc.documentElement.tagName !== 'div' || doc.documentElement.children.length !== 1 || doc.documentElement.firstElementChild?.tagName !== 'svg') return ''
  for (const node of doc.querySelectorAll('*')) {
    if (!/^(div|svg|g|path|line|circle|rect|ellipse|polygon|polyline|text|tspan)$/.test(node.tagName)) return ''
    for (const attr of Array.from(node.attributes)) {
      if (attr.name === 'transform' && /^ *(?:(?:translate|rotate|scale|matrix)\([0-9., +eE-]+\) *)+$/.test(attr.value)) continue
      if (!/^(x|y|x1|y1|x2|y2|width|height|cx|cy|rx|ry|r|d|points|fill|stroke|stroke-width|stroke-dasharray|opacity|font-size|font-weight|text-anchor|stroke-linecap|stroke-linejoin|dx|dy|dominant-baseline|letter-spacing|fill-opacity|stroke-opacity|viewBox)$/.test(attr.name)
        || !/^[a-zA-Z0-9#., +%-]+$/.test(attr.value)) return ''
    }
  }
  return `<!doctype html><html><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'none'; connect-src 'none'; base-uri 'none'; form-action 'none'; frame-src 'none'">
<style>
body{margin:0;color:#153248;font:15px system-ui,sans-serif;overflow-wrap:anywhere}
svg{display:block;width:100%;height:auto;max-height:100vh}
@media(prefers-reduced-motion:no-preference){
svg{animation:enter .24s ease-out}
@keyframes enter{from{opacity:0;translate:0 4px}}
}
</style></head><body>${html}</body></html>`
}
