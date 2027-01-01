"""轨迹构建器：统一记录操作执行后的状态，深拷贝可变对象并检查资源限额。"""

from __future__ import annotations

from time import monotonic
from typing import Any

from videomind.algorithms.models import DemoLimitError, Frame, RunLimits, TreeNode


class TraceBuilder:
    """每个 emit 生成一帧独立快照。限制在生成过程中逐步检查。"""

    def __init__(self, limits: RunLimits | None = None):
        self.limits = limits or RunLimits()
        self.frames: list[dict[str, Any]] = []
        self.nodes: list[dict[str, Any]] = []
        self.results: list[Any] = []
        self.started = monotonic()

    def elapsed(self) -> float:
        return monotonic() - self.started

    def check(self) -> None:
        if len(self.frames) >= self.limits.max_frames:
            raise DemoLimitError(
                f"演示超过 {self.limits.max_frames} 帧上限，请减小输入规模。"
            )
        if self.elapsed() > self.limits.max_seconds:
            raise DemoLimitError(
                f"演示计算超过 {self.limits.max_seconds:g} 秒上限，请减小输入规模。"
            )

    def add_node(
        self,
        node_id: str,
        *,
        parent_id: str | None,
        depth: int,
        choice_index: int | None,
        choice: int | None,
        created_frame: int,
    ) -> dict[str, Any]:
        node = TreeNode(
            id=node_id,
            parent_id=parent_id,
            depth=depth,
            choice_index=choice_index,
            choice=choice,
            created_frame=created_frame,
        ).model_dump()
        self.nodes.append(node)
        return node

    def add_result(self, item: Any) -> int:
        self.results.append(item)
        return len(self.results)

    def emit(
        self,
        event: str,
        line_id: str | None,
        *,
        variables: dict[str, Any],
        stack: list[dict[str, Any]],
        active_node: str | None,
        description: str,
        operands: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self.check()
        frame = Frame(
            index=len(self.frames),
            event=event,
            line_id=line_id,
            variables=_copy(variables),
            stack=[dict(entry) for entry in stack],
            active_node=active_node,
            result_count=len(self.results),
            description=description,
            operands=_copy(operands) if operands is not None else None,
        ).model_dump()
        self.frames.append(frame)
        return frame


def _copy(value):
    """只复制容器，整数等标量保持原值。"""
    if isinstance(value, dict):
        return {key: _copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy(item) for item in value]
    if isinstance(value, tuple):
        return [_copy(item) for item in value]
    return value
