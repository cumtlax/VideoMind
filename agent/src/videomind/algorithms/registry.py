"""算法演示变体注册表。每个变体登记输入约束、模板行映射、事件、组件与验证器。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from videomind.algorithms.models import DemoInputError, RunLimits
from videomind.algorithms.runners import binary_search, permutations


@dataclass(frozen=True)
class Variant:
    algorithm: str
    variant: str
    code_ref: str
    title: str
    components: tuple[str, ...]
    events: tuple[str, ...]
    validate_input: Callable[[Any], dict[str, Any]]
    execute: Callable[[dict[str, Any], RunLimits], dict[str, Any]]
    verify: Callable[[dict[str, Any], dict[str, Any]], None]
    template: Callable[[], dict[str, Any]]


def _binary(variant: str, closed: bool) -> Variant:
    return Variant(
        algorithm="binary_search",
        variant=variant,
        code_ref=f"binary_search.{variant}.python.v1",
        title="704 二分查找 · " + ("闭区间" if closed else "左闭右开"),
        components=("array", "pointers", "code", "variables"),
        events=binary_search.EVENTS,
        validate_input=binary_search.validate,
        execute=lambda payload, limits: binary_search.run(payload, closed, limits),
        verify=lambda payload, trace: binary_search.verify(payload, trace, closed),
        template=lambda: binary_search.template(closed),
    )


REGISTRY: dict[tuple[str, str], Variant] = {
    ("binary_search", "closed"): _binary("closed", True),
    ("binary_search", "half_open"): _binary("half_open", False),
    ("permutations", "used_array"): Variant(
        algorithm="permutations",
        variant="used_array",
        code_ref="permutations.used.python.v1",
        title="46 全排列 · used 数组",
        components=("array", "path", "used", "tree", "stack", "results", "code", "variables"),
        events=permutations.EVENTS,
        validate_input=permutations.validate,
        execute=permutations.run,
        verify=permutations.verify,
        template=permutations.template,
    ),
}


def resolve(algorithm: str, variant: str) -> Variant:
    key = (algorithm, variant)
    spec = REGISTRY.get(key)
    if spec is None:
        raise DemoInputError(f"暂不支持该算法变体：{algorithm}.{variant}")
    return spec


def catalogue() -> list[dict[str, Any]]:
    """供接口或前端展示的变体目录。"""
    return [
        {
            "algorithm": item.algorithm,
            "variant": item.variant,
            "title": item.title,
            "code_ref": item.code_ref,
            "components": list(item.components),
            "events": list(item.events),
        }
        for item in REGISTRY.values()
    ]
