"""仅用于校验历史消息的旧版演示数据。"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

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
