"""Run after npm run build with uv run --no-project --with playwright python frontend/tests/video_switch.py."""

import json
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[2]
DIST = ROOT / "frontend/dist"
trace = json.loads(
    (ROOT / "agent/tests/fixtures/visualization/cycle.json").read_text(encoding="utf8")
)
trace["frames"][0]["stack"] = [
    {"id": str(i), "call": f"inorder({n})", "status": "执行中" if i == 2 else "等待返回"}
    for i, n in enumerate([2, 1, 2])
]
trace["code"]["text"] = "    def numSubarrayProductLessThanK(self, nums: List[int], k: int) -> int:\n" + trace["code"]["text"]
trace["code"]["text"] += "\n    # <img src=x> " + "x" * 120
trace["code"]["text"] += "\n    pass" * 100
trace["code"]["lines"]["80"] = 80
trace["frames"][3]["line_id"] = "80"
trace["frames"][3]["rows"] = [dict(label="当前范围", values=["a", "b"], pointers={"end": 1}, highlight=[0])]
trace["frames"][4]["line_id"] = None
trace.update(visualization_id="demo", title="旧演示")
trace["spec"].update(name="方案甲", summary="读取输入；比较节点；返回结果。", input={"example": "[1,2]"})
trace["alternatives"] = [
    dict(trace, spec=dict(trace["spec"], name="方案乙", summary="检查边界。返回结果。"), frames=trace["frames"][:1], total_steps=0)
]
trace["spec"]["stages"] = [
    dict(title="准备", detail="读取输入", lines=[1]),
    dict(title="查找", detail="比较 `node`", lines=[4]),
]
artifact = {
    "id": "demo",
    "type": "visualization",
    "title": "旧演示",
    "video_id": "old",
}
history = [
    dict(id="question", turn_id="a", role="USER", content="演示这段代码\n    return res", status="COMPLETED",
         created_at="2027-01-01T09:59:59Z"),
    {
        "id": "m",
        "turn_id": "a",
        "role": "ASSISTANT",
        "content": "**已生成**\n\n演示结果为 [0, 6]。",
        "status": "COMPLETED",
        "evidence": [],
        "tools": [],
        "steps": [],
        "learning_artifacts": [
            artifact,
            {
                "id": "notes",
                "type": "note",
                "title": "旧笔记",
                "video_id": "old",
            },
        ],
        "created_at": "2027-01-01T10:00:00Z",
    }
]


def test_switch(browser, local, topics=False):
    generated = []
    catalog = dict(group="demo", items=[dict(title="题甲", methods=["甲"]), dict(title="题乙", methods=["乙"])])

    page = browser.new_page(viewport={"width": 1440, "height": 960})
    page.set_default_timeout(3500)
    page.add_init_script(
        "if (window === top) localStorage.setItem('videomind.access_token','test')"
    )
    current = "old"
    videos = {"old": "滑动窗口"}
    unexpected = []
    delayed = []
    hold = False
    page.on("pageerror", lambda exc: unexpected.append(str(exc)))

    def handle(route):
        nonlocal current
        req = route.request
        path = urlsplit(req.url).path
        if path == "/":
            return route.fulfill(path=DIST / "index.html")
        if path.startswith("/assets/"):
            return route.fulfill(path=DIST / path[1:])
        if path.endswith("/events"):
            return route.fulfill(content_type="text/event-stream", body=": test\n\n")
        if path == "/api/auth/me":
            data = {"id": "user", "username": "test"}
        elif path == "/api/conversations":
            data = [
                {"id": "cid", "title": "回归测试", "updated_at": "2027-01-01T10:00:00Z"}
            ]
        elif path.endswith("/videos"):
            data = [
                {
                    "id": k,
                    "title": title,
                    "task_id": k,
                    "current": k == current,
                    "status": "READY",
                    "duration_ms": 130000,
                    "source_type": "LOCAL" if local else "ONLINE",
                }
                for k, title in videos.items()
            ]
        elif path.endswith("/messages") and req.method == "GET":
            data = history
        elif topics and path.endswith("/messages") and req.method == "POST":
            body = req.post_data_json
            expected = {"visualization_id":"second", "index":1, "method":0} if generated else {"visualization_id":"demo", "index":1}
            assert body["problem"] == expected
            assert body["video_id"] == "old" and "visualization_context" not in body
            generated.append(body)
            data = dict(turn_id="second", answer="已生成", status="COMPLETED", evidence=[],
                        learning_artifacts=[dict(artifact, id="second", title="题乙")])
        elif topics and path in ("/api/visualizations/demo", "/api/visualizations/second"):
            index = int(path.endswith("second"))
            data = json.loads(json.dumps(trace))
            data["visualization_id"] = "second" if index else "demo"
            data["spec"]["problems"] = dict(catalog, index=index, ids={"0":"demo", "1":"second"} if generated else {"0":"demo"})
            if index:
                data["spec"]["input"] = {"example":"[4,5]"}
                if len(generated) == 1:
                    data["spec"]["pending_methods"] = ["备选"]
                    data["alternatives"] = []
        elif path == "/api/visualizations/demo":
            if hold:
                delayed.append(route)
                return
            data = trace
        elif path == "/api/visualizations/demo/run":
            assert req.method == "POST" and req.post_data_json == {"example": "[3,4]"}
            data = json.loads(json.dumps(trace))
            data["example"] = "[3,4]"
            for method in [data, *data["alternatives"]]:
                method["spec"]["input"] = req.post_data_json
        elif path == "/api/notes/notes":
            data = {"id": "notes", "title": "旧笔记", "content": "旧视频专属"}
        elif path in ("/api/videos/upload", "/api/videos/url"):
            videos["new"] = "移动零"
            current = "new"
            data = {"video_id": "new", "task_id": "new", "status": "READY"}
        elif path.endswith("/select"):
            current = path.split("/")[-2]
            data = {}
        else:
            unexpected.append((req.method, path))
            return route.abort()
        route.fulfill(json=data)

    page.route("**/*", handle)
    page.goto("http://localhost/")
    fold = page.locator(".fold-head").first
    notes = page.locator(".fold-head").last
    expect(notes).to_contain_text("旧笔记")
    expect(fold).to_contain_text("旧演示")
    fold.click()
    if topics:
        tabs = page.get_by_role("group", name="选择题目").locator("button")
        expect(tabs).to_have_count(2)
        expect(tabs.nth(1)).to_contain_text("点击生成")
        assert not generated
        tabs.nth(1).click()
        expect(page.locator("#demo-input")).to_have_value("[4,5]")
        tabs.first.click()
        expect(page.locator("#demo-input")).to_have_value("[1,2]")
        tabs.nth(1).click()
        expect(page.locator("#demo-input")).to_have_value("[4,5]")
        assert len(generated) == 1 and not unexpected
        page.get_by_role("button", name="补生成 · 备选").click()
        expect(page.locator(".methods button")).to_have_count(2)
        expect(page.locator(".methods button").nth(1)).to_have_attribute("aria-pressed", "true")
        expect(page.locator(".pending button")).to_have_count(0)
        assert len(generated) == 2 and not unexpected
        page.close()
        print("lazy topics OK")
        return
    expect(page.locator(".topics")).to_have_count(0)
    expect(page.locator(".viz-stage article")).to_have_count(1)
    expect(page.get_by_text("全部步骤", exact=True)).to_have_count(0)
    code = page.locator(".code-scroll")
    expect(code.locator("img")).to_have_count(0)
    expect(code.locator(".active")).to_have_attribute("data-line", "1")
    current_stage = page.locator(".approach li[aria-current=step]")
    expect(current_stage).to_contain_text("准备")
    def check_horizontal_scroll():
        code.evaluate("el => el.scrollLeft = 0")
        assert code.evaluate("""el => {
            const no = el.querySelector('.no'), pre = el.querySelector('pre')
            const style = getComputedStyle(el)
            const height = parseFloat(style.fontSize) * 1.5
            const rows = [...el.querySelectorAll('.line')]
            if (rows.length < 100 || !rows.every(row =>
                Math.abs(row.getBoundingClientRect().height - height) < 0.1 &&
                row.querySelector('.no').offsetWidth === no.offsetWidth &&
                getComputedStyle(row.querySelector('.no')).whiteSpace === 'nowrap'
            )) return false
            const left = no.getBoundingClientRect().left, start = pre.getBoundingClientRect().left
            el.scrollLeft = 100
            return el.scrollLeft > 0 && no.getBoundingClientRect().left === left
                && pre.getBoundingClientRect().left < start
                && pre.offsetHeight <= Math.ceil(parseFloat(getComputedStyle(pre).lineHeight))
                && el.querySelector('.active').offsetWidth >= el.scrollWidth - 1
        }""")
    check_horizontal_scroll()
    page.evaluate("navigator.clipboard.writeText = async text => { window.copied = text }")
    for label, message in zip(["复制提问", "复制回复"], history):
        button = page.get_by_role("button", name=label, exact=True)
        actions = button.locator("..")
        page.mouse.move(0, 0)
        expect(actions).to_have_css("opacity", "0")
        actions.locator("..").hover()
        expect(actions).to_have_css("opacity", "1")
        expect(actions.locator("time")).to_have_attribute("datetime", message["created_at"])
        button.click()
        expect(button).to_have_text("已复制")
        assert page.evaluate("window.copied") == message["content"]
    page.get_by_role("button", name="复制代码").click()
    expect(page.get_by_role("button", name="复制代码")).to_have_text("已复制")
    page.evaluate("() => { navigator.clipboard.writeText = async () => { throw new Error('denied') } }")
    copy_reply = page.get_by_role("button", name="复制回复", exact=True)
    page.locator(".feed .prose").first.hover()
    copy_reply.click()
    expect(copy_reply).to_have_text("请手动复制")
    assert page.evaluate("window.copied") == trace["code"]["text"]
    page.get_by_role("button", name="展开代码").click()
    dialog = page.get_by_role("dialog", name="教学代码")
    expect(dialog).to_be_visible()
    assert dialog.evaluate("el => el.offsetWidth > 700")
    check_horizontal_scroll()
    page.keyboard.press("Escape")
    expect(dialog).to_have_count(0)
    page.get_by_role("button", name="展开代码").click()
    page.get_by_role("button", name="收起代码").click()
    graph = page.locator(".graph-scroll")
    fits = "el => el.scrollWidth <= el.clientWidth + 1 && el.scrollHeight <= el.clientHeight + 1"
    assert graph.evaluate(fits)
    page.get_by_role("button", name="缩小图形").click()
    expect(page.locator(".zoom span")).to_have_text("75%")
    page.get_by_role("button", name="适配", exact=True).click()
    for _ in range(4):
        page.get_by_role("button", name="放大图形").click()
    expect(page.locator(".zoom span")).to_have_text("200%")
    assert not graph.evaluate(fits)
    graph.scroll_into_view_if_needed()
    box = graph.bounding_box()
    x, y = box["x"] + box["width"]/2, box["y"] + box["height"]/2
    before = graph.evaluate("el => el.scrollLeft")
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x - 40, y)
    page.mouse.up()
    assert graph.evaluate("el => el.scrollLeft") > before
    check_horizontal_scroll()
    stack = page.locator(".stack-panel li")
    expect(stack).to_have_count(3)
    assert stack.evaluate_all("""items => new Set(items.map(el => [el.offsetWidth, el.offsetHeight].join())).size === 1
        && items.every(el => getComputedStyle(el.firstElementChild).font === getComputedStyle(el.lastElementChild).font)
        && items[0].closest('.stack-panel').offsetWidth <= items[0].closest('.viz-stage').offsetWidth""")
    page.get_by_role("button", name="下一步", exact=True).click()
    expect(page.locator(".viz-stage article")).to_have_count(1)
    expect(page.get_by_role("slider", name="演示进度")).to_have_value("1")
    expect(code.locator(".active")).to_have_attribute("data-line", "4")
    assert code.evaluate("el => el.scrollLeft") == 100
    forward = page.get_by_role("button", name="下一步", exact=True)
    code.evaluate("el => el.scrollTop = el.scrollHeight")
    forward.click()
    expect(code.locator(".active")).to_have_attribute("data-line", "4")
    assert code.evaluate("el => el.scrollTop") == 0
    forward.click()
    expect(code.locator(".active")).to_have_attribute("data-line", "80")
    assert code.evaluate("""el => {
        const row = el.querySelector('.active')
        return Math.abs(row.offsetTop - el.scrollTop - (el.clientHeight - row.offsetHeight)/2) < 2
    }""")
    expect(page.locator(".view-row .cell.marked .tile")).to_have_text("a")
    expect(page.locator(".view-row .cell:not(.marked) .tags")).to_have_text("end")
    position = code.evaluate("el => el.scrollTop")
    forward.click()
    expect(code.locator(".active")).to_have_count(0)
    assert code.evaluate("el => el.scrollTop") == position
    for _ in range(3):
        page.get_by_role("button", name="上一步", exact=True).click()
    expect(page.locator(".zoom span")).to_have_text("200%")
    page.get_by_role("button", name="适配", exact=True).click()
    assert graph.evaluate(fits)
    toggle = page.locator(".viz-head button")
    toggle.click()
    expect(toggle).to_have_text("恢复")
    def check_layout(side_by_side):
        page.wait_for_function("""side => {
            const rect = selector => document.querySelector(selector).getBoundingClientRect()
            const stage = rect('.viz-stage'), code = rect('.viz-bottom .code'), idea = rect('.approach')
            return side ? code.left >= stage.right && idea.left >= stage.right &&
                          code.bottom <= idea.top && code.top < stage.top
                        : code.top >= stage.bottom && idea.top >= stage.bottom
        }""", arg=side_by_side)
    check_layout(True)
    expect(code.locator(".active")).to_have_attribute("data-line", "4")
    expect(current_stage).to_contain_text("查找")
    check_horizontal_scroll()
    page.set_viewport_size({"width": 820, "height": 960})
    check_layout(False)
    page.set_viewport_size({"width": 1440, "height": 960})
    check_layout(True)
    toggle.click()
    check_layout(False)
    expect(page.get_by_role("slider", name="演示进度")).to_have_value("1")
    field = page.locator("#demo-input")
    expect(field).to_have_attribute("maxlength", "4096")
    restore = page.get_by_role("button", name="恢复视频案例")
    expect(restore).to_be_disabled()
    field.fill("[3,4]")
    second = page.locator(".methods button").nth(1)
    points = page.locator(".approach li")
    expect(current_stage).to_contain_text("查找")
    expect(current_stage.locator("code")).to_have_text("node")
    second.click()
    expect(points).to_have_text(["检查边界。", "返回结果。"])
    expect(current_stage).to_have_count(0)
    expect(page.locator(".viz-player .controls")).to_have_count(0)
    expect(page.locator(".viz-stage article")).to_be_visible()
    expect(page.locator(".viz-player .explain")).to_contain_text(trace["frames"][0]["description"])
    expect(field).to_have_value("[3,4]")
    field.press("Enter")
    expect(page.locator(".viz-player .rerun button.primary")).to_be_enabled()
    expect(second).to_have_attribute("aria-pressed", "true")
    page.locator(".methods button").first.click()
    expect(field).to_have_value("[3,4]")
    restore.click()
    expect(field).to_have_value("[1,2]")
    expect(restore).to_be_disabled()
    page.locator(".viz-player input[type=range]").press("End")
    if local:
        page.locator("input[type=file]").first.set_input_files(
            {"name": "demo.mp4", "mimeType": "video/mp4", "buffer": b"video"}
        )
    else:
        page.locator(".composer textarea").fill(
            "https://www.bilibili.com/video/BV1qqHKetETN"
        )
    page.get_by_role("button", name="发送问题").click()
    new = page.locator(".video-pick").last
    expect(new).to_contain_text("移动零")
    expect(new).to_have_attribute("aria-pressed", "true")
    expect(page.locator(".viz-player")).to_have_count(0)
    fold.click()
    expect(page.get_by_text("还没有动态演示", exact=True)).to_be_visible()
    notes.click()
    expect(page.get_by_text("还没有学习笔记", exact=True)).to_be_visible()
    page.locator(".video-pick").first.click()
    expect(notes).to_contain_text("旧笔记")
    expect(fold).to_contain_text("旧演示")
    new.click()
    expect(page.locator(".viz-player")).to_have_count(0)
    page.locator(".viz-card .open").click()
    expect(page.locator(".video-pick").first).to_have_attribute("aria-pressed", "true")
    expect(page.locator(".viz-player")).to_be_visible()
    new.click()
    expect(page.locator(".viz-player")).to_have_count(0)
    page.reload()
    expect(new).to_have_attribute("aria-pressed", "true")
    expect(page.locator(".viz-player")).to_have_count(0)
    # A previous video's history request finishes after selecting a fresh video.
    hold = True
    old = page.locator(".video-pick").first
    with page.expect_request("**/api/visualizations/demo"):
        old.click()
    expect(old).to_have_attribute("aria-pressed", "true")
    new.click()
    expect(new).to_have_attribute("aria-pressed", "true")
    with page.expect_response("**/api/visualizations/demo"):
        delayed.pop().fulfill(json=trace)
    fold.click()
    expect(page.get_by_text("还没有动态演示", exact=True)).to_be_visible()
    expect(page.locator(".viz-player")).to_have_count(0)
    assert not unexpected, unexpected
    page.close()
    print("local" if local else "Bilibili", "OK")


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        for is_local in [False, True]:
            test_switch(browser, is_local)
        test_switch(browser, False, topics=True)
        browser.close()
