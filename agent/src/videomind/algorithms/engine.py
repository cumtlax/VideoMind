"""演示引擎入口：校验输入、运行注册的 runner、独立校验并复验编码大小。"""

from __future__ import annotations

import os
from typing import Any

from videomind.algorithms import registry
from videomind.algorithms.models import (
    ENGINE_VERSION,
    DemoInputError,
    DemoLimitError,
    DemoTrace,
    RunLimits,
)


def _env_number(name: str, default, kind):
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = kind(raw)
    except ValueError:
        raise ValueError(f".env 中 {name} 需要填写有效数字") from None
    if value <= 0:
        raise ValueError(f".env 中 {name} 需要大于 0")
    return value


def limits_from_env() -> RunLimits:
    return RunLimits(
        max_frames=_env_number("VIDEOMIND_DEMO_MAX_FRAMES", 5000, int),
        max_bytes=_env_number("VIDEOMIND_DEMO_MAX_BYTES", 4 * 1024 * 1024, int),
        max_seconds=_env_number("VIDEOMIND_DEMO_MAX_SECONDS", 2.0, float),
    )


def run_demo(
    algorithm: str,
    variant: str,
    payload: Any,
    limits: RunLimits | None = None,
) -> DemoTrace:
    """返回只含核心内容的轨迹；ID、来源与版本包装由应用服务完成。"""
    spec = registry.resolve(algorithm, variant)
    active = limits or limits_from_env()
    validated = spec.validate_input(payload)
    raw = spec.execute(validated, active)
    spec.verify(validated, raw)
    template = spec.template()
    trace = DemoTrace(
        engine_version=ENGINE_VERSION,
        algorithm=spec.algorithm,
        variant=spec.variant,
        spec={"algorithm": spec.algorithm, "variant": spec.variant, "input": validated},
        code_ref=spec.code_ref,
        code={
            "language": template.get("language", "python"),
            "ref": spec.code_ref,
            "text": template["text"],
            "lines": template["lines"],
        },
        frames=raw["frames"],
        nodes=raw["nodes"],
        results=raw["results"],
        result=raw["result"],
        total_steps=len(raw["frames"]) - 1,
    )
    if trace.total_steps < 0:
        raise DemoInputError("演示未产生任何帧")
    encoded = trace.model_dump_json().encode("utf-8")
    if len(encoded) > active.max_bytes:
        raise DemoLimitError(
            f"演示轨迹编码后约 {len(encoded) / 1024:.0f} KiB，超过 {active.max_bytes // 1024} KiB 上限。"
        )
    return trace


__all__ = ["catalogue", "limits_from_env", "run_demo", "DemoInputError", "DemoLimitError"]

catalogue = registry.catalogue
