"""46 全排列（used 数组法，按原数组顺序扫描）的确定性轨迹。"""

from __future__ import annotations

from itertools import permutations
from typing import Any

from videomind.algorithms.models import MAX_SAFE_INTEGER, DemoInputError
from videomind.algorithms.trace import TraceBuilder

EVENTS = (
    "init",
    "scan",
    "skip",
    "mark_used",
    "append_path",
    "enter",
    "save_copy",
    "return",
    "pop_path",
    "release_used",
    "done",
)

_LINES: list[tuple[str | tuple[str, ...] | None, str]] = [
    (None, "def permute(nums: list[int]) -> list[list[int]]:"),
    ("init_used", "    used = [False] * len(nums)"),
    ("init_path", "    path: list[int] = []"),
    ("init_results", "    results: list[list[int]] = []"),
    (None, ""),
    ("def_dfs", "    def dfs() -> None:"),
    ("check_complete", "        if len(path) == len(nums):"),
    ("save_copy", "            results.append(path.copy())"),
    ("leaf_return", "            return"),
    ("scan", "        for i in range(len(nums)):"),
    ("skip", "            if used[i]:"),
    ("skip_continue", "                continue"),
    ("mark_used", "            used[i] = True"),
    ("append_path", "            path.append(nums[i])"),
    (("enter", "return"), "            dfs()"),
    ("pop_path", "            path.pop()"),
    ("release_used", "            used[i] = False"),
    (None, ""),
    ("start", "    dfs()"),
    ("return_results", "    return results"),
]


def template() -> dict[str, Any]:
    mapping: dict[str, int] = {}
    for number, (line_id, _) in enumerate(_LINES, 1):
        for name in (line_id if isinstance(line_id, tuple) else (line_id,) if line_id else ()):
            mapping.setdefault(name, number)
    return {
        "language": "python",
        "text": "\n".join(text for _, text in _LINES),
        "lines": mapping,
    }


def validate(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise DemoInputError("全排列输入需为包含 nums 的对象")
    unknown = sorted(set(payload) - {"nums"})
    if unknown:
        raise DemoInputError("不支持的输入字段：" + "、".join(unknown))
    if "nums" not in payload:
        raise DemoInputError("缺少整数数组 nums")
    nums = payload["nums"]
    if not isinstance(nums, list):
        raise DemoInputError("nums 需为整数数组")
    if not 1 <= len(nums) <= 5:
        raise DemoInputError("全排列支持 1 至 5 个整数")
    for index, value in enumerate(nums):
        if type(value) is not int:
            raise DemoInputError(f"nums[{index}] 需为整数，不接受布尔、小数或字符串")
        if abs(value) > MAX_SAFE_INTEGER:
            raise DemoInputError(f"nums[{index}] 超出安全整数范围（绝对值不超过 2^53−1）")
    if len(set(nums)) != len(nums):
        raise DemoInputError("全排列暂不支持重复值，请使用互不相同的整数")
    return {"nums": list(nums)}


def run(payload: dict[str, Any], limits) -> dict[str, Any]:
    nums = payload["nums"]
    size = len(nums)
    used = [False] * size
    path: list[int] = []
    trace = TraceBuilder(limits)
    stack: list[dict[str, Any]] = [{"depth": 0, "node": "0", "i": 0}]
    nodes: list[dict[str, Any]] = []
    root = trace.add_node("0", parent_id=None, depth=0, choice_index=None, choice=None, created_frame=0)
    nodes.append(root)
    active: str | None = "0"

    def variables() -> dict[str, Any]:
        return {"i": stack[-1]["i"] if stack else size, "path": path, "used": used}

    def emit(event: str, line_id: str | None, description: str, operands: dict[str, Any] | None = None):
        return trace.emit(
            event,
            line_id,
            variables=variables(),
            stack=stack,
            active_node=active,
            description=description,
            operands=operands,
        )

    emit("init", None, "初始状态：路径为空，所有数字均未使用。")

    def dfs(node_id: str, depth: int) -> None:
        nonlocal active
        stack[-1]["i"] = 0
        for index in range(size):
            stack[-1]["i"] = index
            value = nums[index]
            emit("scan", "scan", f"检查下标 {index}（数字 {value}）。", {"index": index, "value": value})
            if used[index]:
                emit("skip", "skip", f"数字 {value} 已使用，跳过。", {"index": index, "value": value})
                continue
            used[index] = True
            emit("mark_used", "mark_used", f"标记数字 {value} 已使用。", {"index": index, "value": value})
            path.append(value)
            emit("append_path", "append_path", f"把数字 {value} 加入当前路径。", {"index": index, "value": value})
            child_id = f"{node_id}/{index}"
            child_depth = depth + 1
            created_frame = len(trace.frames)
            node = trace.add_node(
                child_id,
                parent_id=node_id,
                depth=child_depth,
                choice_index=index,
                choice=value,
                created_frame=created_frame,
            )
            nodes.append(node)
            stack.append({"depth": child_depth, "node": child_id, "i": index})
            active = child_id
            emit(
                "enter",
                "enter",
                f"选择数字 {value}，进入第 {child_depth} 层递归。",
                {"index": index, "value": value},
            )
            if child_depth == size:
                trace.add_result(list(path))
                emit(
                    "save_copy",
                    "save_copy",
                    f"路径长度达到 {size}，深拷贝保存一个排列：{list(path)}。",
                    {"saved": list(path)},
                )
            else:
                dfs(child_id, child_depth)
            stack.pop()
            active = node_id
            stack[-1]["i"] = index
            emit(
                "return",
                "return",
                f"子调用返回，回到第 {depth} 层递归，继续处理上一层。",
                {"index": index, "value": value},
            )
            path.pop()
            emit(
                "pop_path",
                "pop_path",
                f"刚移除数字 {value}，下一步释放它的使用标记。",
                {"index": index, "value": value},
            )
            used[index] = False
            emit(
                "release_used",
                "release_used",
                f"释放数字 {value} 的使用标记。",
                {"index": index, "value": value},
            )

    dfs("0", 0)
    stack.clear()
    active = None
    emit("done", None, f"全部完成：共生成 {len(trace.results)} 个排列。")
    return {
        "frames": trace.frames,
        "nodes": trace.nodes,
        "results": trace.results,
        "result": list(trace.results),
    }


def verify(payload: dict[str, Any], trace: dict[str, Any]) -> None:
    """独立校验：结果与标准库一致、节点稳定、撤销过渡差异明确、末态恢复空状态。"""
    nums = payload["nums"]
    size = len(nums)
    frames = trace["frames"]
    nodes = trace["nodes"]
    assert frames and frames[0]["event"] == "init", "第 0 帧必须是初始化"
    assert frames[-1]["event"] == "done", "缺少明确终态"
    expected = [list(item) for item in permutations(nums)]
    assert trace["results"] == expected, "排列结果或顺序与标准库不一致"
    assert trace["result"] == expected
    ids = [node["id"] for node in nodes]
    assert len(ids) == len(set(ids)), "树节点 id 不唯一"
    assert nodes[0]["id"] == "0" and nodes[0]["parent_id"] is None and nodes[0]["created_frame"] == 0
    known = {"0": nodes[0]}
    for node in nodes[1:]:
        parent = known.get(node["parent_id"])
        assert parent is not None, "节点父引用缺失或晚于子节点创建"
        assert node["depth"] == parent["depth"] + 1, "节点深度与父节点不符"
        assert node["id"] == f"{parent['id']}/{node['choice_index']}", "节点 id 未按选择下标路径生成"
        assert node["choice"] == nums[node["choice_index"]], "节点选择值与下标不符"
        known[node["id"]] = node
    previous: dict[str, Any] | None = None
    results: list[list[int]] = []
    for number, frame in enumerate(frames):
        assert frame["index"] == number, "帧下标不连续"
        event = frame["event"]
        variables = frame["variables"]
        used = variables["used"]
        path = variables["path"]
        assert len(used) == size
        if event == "init":
            assert path == [] and used == [False] * size
            assert len(frame["stack"]) == 1 and frame["stack"][0]["node"] == "0"
            assert frame["active_node"] == "0" and frame["result_count"] == 0
        if event == "mark_used":
            index = frame["operands"]["index"]
            assert used[index] is True, "mark_used 后 used 未置位"
            assert len(path) == sum(used) - 1, "mark_used 后 path 不应已包含新数字"
        if event in ("append_path", "enter", "save_copy", "return", "pop_path", "scan", "skip"):
            if event != "pop_path":
                assert len(path) == sum(used), f"{event} 后 path 与 used 不一致"
        if event == "pop_path":
            index = frame["operands"]["index"]
            assert len(path) == sum(used) - 1, "pop_path 后 path 已缩短但 used 仍应保持置位"
            assert used[index] is True, "pop_path 后 used[index] 应仍为 true"
            assert previous is not None and len(path) == len(previous["variables"]["path"]) - 1
        if event == "release_used":
            index = frame["operands"]["index"]
            assert used[index] is False, "release_used 后 used 未释放"
            assert len(path) == sum(used), "release_used 后 path 与 used 不一致"
        if event == "save_copy":
            assert len(path) == size
            saved = list(frame["operands"]["saved"])
            assert saved == path
            results.append(saved)
            assert frame["result_count"] == len(results), "result_count 与实际保存数量不符"
        if frame["result_count"] < (previous["result_count"] if previous else 0):
            raise AssertionError("result_count 不应回退")
        if frame["result_count"] > len(trace["results"]):
            raise AssertionError("历史帧泄漏未来结果")
        if event in ("return", "pop_path", "release_used"):
            assert frame["active_node"] is not None
            assert frame["stack"] and frame["stack"][-1]["node"] == frame["active_node"], (
                "返回后栈顶应指向当前父调用"
            )
            assert frame["variables"]["i"] == frame["operands"]["index"], (
                "返回后变量 i 应恢复为父调用当前下标，而非子调用局部 i"
            )
        if event == "enter":
            assert frame["stack"][-1]["node"] == frame["active_node"], "enter 后栈顶应为子节点"
            node = known[frame["active_node"]]
            assert node["created_frame"] == number, "节点创建帧与 enter 帧不一致"
        if event == "skip":
            index = frame["operands"]["index"]
            assert used[index] is True, "skip 只能发生在已使用下标上"
        if event == "done":
            assert frame["stack"] == [] and frame["active_node"] is None
            assert path == [] and used == [False] * size
            assert frame["result_count"] == len(trace["results"])
        previous = frame
    assert len(results) == len(expected), "保存的排列数量不足"
    for saved, item in zip(results, expected, strict=True):
        assert saved == item, "保存的排列内容被后续回溯修改"
