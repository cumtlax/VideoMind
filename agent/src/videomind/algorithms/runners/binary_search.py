"""704 二分查找（闭区间 / 左闭右开）的确定性轨迹。"""

from __future__ import annotations

from typing import Any

from videomind.algorithms.models import MAX_SAFE_INTEGER, DemoInputError
from videomind.algorithms.trace import TraceBuilder

EVENTS = ("init", "compare", "move_left", "move_right", "found", "not_found")

_CLOSED_LINES: list[tuple[str | None, str]] = [
    (None, "def binary_search(nums: list[int], target: int) -> int:"),
    ("init", "    left, right = 0, len(nums) - 1"),
    ("loop", "    while left <= right:"),
    ("mid", "        mid = (left + right) // 2"),
    ("cmp_eq", "        if nums[mid] == target:"),
    ("found", "            return mid"),
    ("cmp_lt", "        if nums[mid] < target:"),
    ("move_left", "            left = mid + 1"),
    ("cmp_gt", "        else:"),
    ("move_right", "            right = mid - 1"),
    ("not_found", "    return -1"),
]

_HALF_OPEN_LINES: list[tuple[str | None, str]] = [
    (None, "def binary_search(nums: list[int], target: int) -> int:"),
    ("init", "    left, right = 0, len(nums)"),
    ("loop", "    while left < right:"),
    ("mid", "        mid = left + (right - left) // 2"),
    ("cmp_eq", "        if nums[mid] == target:"),
    ("found", "            return mid"),
    ("cmp_lt", "        if nums[mid] < target:"),
    ("move_left", "            left = mid + 1"),
    ("cmp_gt", "        else:"),
    ("move_right", "            right = mid"),
    ("not_found", "    return -1"),
]


def template(closed: bool) -> dict[str, Any]:
    lines = _CLOSED_LINES if closed else _HALF_OPEN_LINES
    mapping = {line_id: number for number, (line_id, _) in enumerate(lines, 1) if line_id}
    return {
        "language": "python",
        "text": "\n".join(text for _, text in lines),
        "lines": mapping,
    }


def validate(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise DemoInputError("二分查找输入需为包含 nums 与 target 的对象")
    unknown = sorted(set(payload) - {"nums", "target"})
    if unknown:
        raise DemoInputError("不支持的输入字段：" + "、".join(unknown))
    if "nums" not in payload:
        raise DemoInputError("缺少整数数组 nums")
    nums = payload["nums"]
    if not isinstance(nums, list):
        raise DemoInputError("nums 需为整数数组")
    if len(nums) > 64:
        raise DemoInputError("二分查找最多支持 64 个整数")
    for index, value in enumerate(nums):
        if type(value) is not int:
            raise DemoInputError(f"nums[{index}] 需为整数，不接受布尔、小数或字符串")
        if abs(value) > MAX_SAFE_INTEGER:
            raise DemoInputError(f"nums[{index}] 超出安全整数范围（绝对值不超过 2^53−1）")
    if any(nums[i] > nums[i + 1] for i in range(len(nums) - 1)):
        raise DemoInputError("二分查找要求 nums 为非降序整数数组")
    if "target" not in payload:
        raise DemoInputError("二分查找需要整数 target")
    target = payload["target"]
    if type(target) is not int:
        raise DemoInputError("target 需为整数，不接受布尔、小数或字符串")
    if abs(target) > MAX_SAFE_INTEGER:
        raise DemoInputError("target 超出安全整数范围（绝对值不超过 2^53−1）")
    return {"nums": list(nums), "target": target}


def _bounds_text(closed: bool, left: int, right: int) -> str:
    return f"[{left}, {right}]" if closed else f"[{left}, {right})"


def run(payload: dict[str, Any], closed: bool, limits) -> dict[str, Any]:
    nums = payload["nums"]
    target = payload["target"]
    size = len(nums)
    trace = TraceBuilder(limits)
    left, right = 0, size - 1 if closed else size
    trace.emit(
        "init",
        None,
        variables={"left": left, "right": right, "mid": None, "target": target},
        stack=[],
        active_node=None,
        description=f"初始状态：在{'闭区间' if closed else '左闭右开区间'} "
        f"{_bounds_text(closed, left, right)} 中查找 {target}。",
    )
    mid: int | None = None
    while left <= right if closed else left < right:
        mid = (left + right) // 2 if closed else left + (right - left) // 2
        value = nums[mid]
        variables = {"left": left, "right": right, "mid": mid, "target": target}
        if value == target:
            trace.emit(
                "compare",
                "cmp_eq",
                variables=variables,
                stack=[],
                active_node=None,
                operands={"value": value, "target": target, "relation": "eq", "excluded": []},
                description=f"比较 nums[{mid}] = {value} 与目标 {target}：相等。",
            )
            position = trace.add_result(mid)
            assert position == 1
            trace.emit(
                "found",
                "found",
                variables=variables,
                stack=[],
                active_node=None,
                operands={"value": value, "target": target, "index": mid},
                description=f"命中目标，返回下标 {mid}。",
            )
            return _finish(trace, mid)
        if value < target:
            excluded = [left, mid]
            trace.emit(
                "compare",
                "cmp_lt",
                variables=variables,
                stack=[],
                active_node=None,
                operands={"value": value, "target": target, "relation": "lt", "excluded": excluded},
                description=f"比较 nums[{mid}] = {value} < {target}：目标只可能在右半段，"
                f"排除下标 {excluded[0]}–{excluded[1]}。",
            )
            previous = left
            left = mid + 1
            trace.emit(
                "move_left",
                "move_left",
                variables={"left": left, "right": right, "mid": mid, "target": target},
                stack=[],
                active_node=None,
                operands={"from": previous, "to": left},
                description=f"移动左边界：left 从 {previous} 变为 {left}。",
            )
        else:
            excluded = [mid, right] if closed else [mid, max(mid, right - 1)]
            span = (
                f"排除下标 {excluded[0]}–{excluded[1]}"
                if excluded[1] > excluded[0]
                else f"排除下标 {excluded[0]}"
            )
            trace.emit(
                "compare",
                "cmp_gt",
                variables=variables,
                stack=[],
                active_node=None,
                operands={"value": value, "target": target, "relation": "gt", "excluded": excluded},
                description=f"比较 nums[{mid}] = {value} > {target}：目标只可能在左半段，{span}。",
            )
            previous = right
            right = mid - 1 if closed else mid
            trace.emit(
                "move_right",
                "move_right",
                variables={"left": left, "right": right, "mid": mid, "target": target},
                stack=[],
                active_node=None,
                operands={"from": previous, "to": right},
                description=f"移动右边界：right 从 {previous} 变为 {right}。",
            )
    variables = {"left": left, "right": right, "mid": mid, "target": target}
    relation = ">" if closed else "="
    trace.emit(
        "not_found",
        "not_found",
        variables=variables,
        stack=[],
        active_node=None,
        operands={"left": left, "right": right, "target": target},
        description=f"搜索区间为空（left={left} {relation} right={right}），"
        f"未找到目标 {target}，返回 -1。",
    )
    return _finish(trace, -1)


def _finish(trace: TraceBuilder, result: int) -> dict[str, Any]:
    return {
        "frames": trace.frames,
        "nodes": trace.nodes,
        "results": trace.results,
        "result": result,
    }


def verify(payload: dict[str, Any], trace: dict[str, Any], closed: bool) -> None:
    """独立校验轨迹：边界只在移动事件改变、区间单调收紧、命中下标真实存在。"""
    nums = payload["nums"]
    target = payload["target"]
    size = len(nums)
    frames = trace["frames"]
    assert frames, "轨迹为空"
    assert frames[0]["event"] == "init", "第 0 帧必须是初始化"
    result = trace["result"]
    if result == -1:
        assert target not in nums, "结果为 -1 但目标存在"
        assert frames[-1]["event"] == "not_found", "未命中终态缺失"
    else:
        assert 0 <= result < size and nums[result] == target, "命中下标不是有效答案"
        assert frames[-1]["event"] == "found", "命中终态缺失"
        assert frames[-1]["variables"]["mid"] == result, "终态 mid 与返回值不一致"
    previous: dict[str, Any] | None = None
    for number, frame in enumerate(frames):
        assert frame["index"] == number, "帧下标不连续"
        variables = frame["variables"]
        left, right = variables["left"], variables["right"]
        if number == 0:
            assert left == 0, "初始 left 必须为 0"
            assert right == (size - 1 if closed else size), "初始 right 与区间类型不符"
        else:
            assert previous is not None
            before_left, before_right = previous["variables"]["left"], previous["variables"]["right"]
            if frame["event"] in ("move_left", "move_right"):
                before_size = before_right - before_left + 1 if closed else before_right - before_left
                after_size = right - left + 1 if closed else right - left
                assert after_size < before_size, "移动边界后搜索区间没有严格缩小"
            else:
                assert (left, right) == (before_left, before_right), "非移动事件改变了搜索边界"
        mid = variables["mid"]
        if frame["event"] in ("compare", "found"):
            assert mid is not None and 0 <= mid < size, "访问了越界下标"
            expected_mid = (left + right) // 2 if closed else left + (right - left) // 2
            assert mid == expected_mid, "mid 计算与区间不符"
        if frame["event"] == "compare":
            operands = frame["operands"]
            assert operands["value"] == nums[mid], "比较操作数不是 nums[mid]"
            assert operands["target"] == target, "比较操作数不是 target"
            relation = operands["relation"]
            if relation == "eq":
                assert nums[mid] == target
            elif relation == "lt":
                assert nums[mid] < target
                assert operands["excluded"] == [left, mid], "左半排除区间不符"
            else:
                assert nums[mid] > target
                assert operands["excluded"][0] == mid, "右半排除区间不符"
        if frame["event"] == "move_left":
            assert right == previous["variables"]["right"], "move_left 不应改变 right"
            assert left > previous["variables"]["left"], "left 未增加"
        if frame["event"] == "move_right":
            assert left == previous["variables"]["left"], "move_right 不应改变 left"
            assert right < previous["variables"]["right"], "right 未减少"
        previous = frame
    last = frames[-1]["variables"]
    assert result == -1 or frames[-1]["event"] == "found"
    if result == -1:
        empty = last["left"] > last["right"] if closed else last["left"] == last["right"]
        assert empty, "未命中终态区间不为空"
    assert trace["results"] == ([result] if result != -1 else []), "结果列表与返回值不符"
