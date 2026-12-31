"""演示只保存受限的输入数据。算法状态由网页按固定规则计算。"""

import json
from typing import Annotated, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from videomind.generation.prompts import VISUALIZATION_RULES
from videomind.runtime.model import invoke_at
from videomind.runtime.telemetry import report
from videomind.utils import english, parse


class FlowStep(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=24)]
    detail: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=180)]


class Visualization(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["sliding_window", "binary_search", "bubble_sort", "flow"]
    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]
    values: list[Annotated[int, Field(strict=True, ge=-999, le=999)]] = Field(default_factory=list, max_length=10)
    target: int | None = Field(default=None, strict=True, ge=-9999, le=9999)
    steps: list[FlowStep] = Field(default_factory=list, max_length=10)

    @model_validator(mode="after")
    def check_inputs(self):
        if self.kind == "flow":
            if len(self.steps) < 2 or self.values or self.target is not None:
                raise ValueError("流程演示只传标题和 2 至 10 个 steps")
            return self
        if not self.values or self.steps:
            raise ValueError("算法演示传入 1 至 10 个整数，省略 steps")
        if self.kind == "bubble_sort":
            if self.target is not None:
                raise ValueError("冒泡排序无需目标值")
        elif self.target is None:
            raise ValueError("请提供目标值 target")
        elif self.kind == "sliding_window" and min(self.target, *self.values) <= 0:
            raise ValueError("最短子数组演示只支持正整数")
        elif self.kind == "binary_search" and self.values != sorted(self.values):
            raise ValueError("二分查找需要升序数组")
        return self



def prepare_visualization(ctx, spec: Visualization, video_id: str, source_ids: list[str]):
    if len(ctx.visualizations) >= 3:
        raise ValueError("每次最多生成三个演示")
    if len(source_ids) > 8:
        raise ValueError("只选取最相关的 1 至 8 个来源")
    sources = []
    if source_ids or video_id or ctx.pinned is not None or ctx.touched:
        row = ctx.select(video_id)
        ctx.need(row, "any")
        refs = ctx.visualization_sources(row)
        if not source_ids or any(
            key not in refs or key not in ctx.seen or refs[key]["type"] == "VIDEO_METADATA"
            for key in source_ids
        ):
            raise ValueError("先检索当前视频，再提供本轮可见且属于该视频的 source_ids")
        sources = [refs[key] for key in dict.fromkeys(source_ids)]
    payload = {"question": ctx.question, "example": spec.model_dump(), "sources": sources}
    report("verify")
    reply = invoke_at(ctx.model, "visualization_review", [
        SystemMessage(content=VISUALIZATION_RULES), HumanMessage(content=json.dumps(payload, ensure_ascii=False))
    ])
    verdict = parse(reply.content)
    if not isinstance(verdict, dict) or verdict.get("supported") is not True:
        raise ValueError("请核对演示主题、输入和来源，修正后再调用，无法核实时说明限制")
    if sources:
        if ctx.select(str(row.id)).task_id != row.task_id:
            raise ValueError("演示期间视频任务已变化")
        ctx.touched.add(row.id)
        ctx.output_keys.update(source_ids)
    ctx.visualizations.append(spec.model_dump())
    return ("Illustrative example: " if english(ctx.question) else "动态示例 · ") + spec.title
