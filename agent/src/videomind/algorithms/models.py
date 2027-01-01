"""确定性算法演示协议 v2 的 Python 数据模型。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

SCHEMA_VERSION = 2
ENGINE_VERSION = "1.0"
MAX_SAFE_INTEGER = 2**53 - 1


class DemoInputError(ValueError):
    """输入不满足算法约束，消息可直接展示给用户。"""


class DemoLimitError(ValueError):
    """演示超出帧数、体积、时间或规模限制。"""


class Frame(BaseModel):
    index: int = Field(ge=0)
    event: str
    line_id: str | None = None
    phase: Literal["after"] = "after"
    variables: dict[str, Any] = Field(default_factory=dict)
    stack: list[dict[str, Any]] = Field(default_factory=list)
    active_node: str | None = None
    result_count: int = Field(default=0, ge=0)
    description: str = ""
    operands: dict[str, Any] | None = None


class TreeNode(BaseModel):
    id: str
    parent_id: str | None = None
    depth: int = Field(ge=0)
    choice_index: int | None = None
    choice: int | None = None
    created_frame: int = Field(ge=0)


class CodeBlock(BaseModel):
    language: str = "python"
    ref: str
    text: str
    lines: dict[str, int]


class DemoTrace(BaseModel):
    schema_version: int = SCHEMA_VERSION
    engine_version: str = ENGINE_VERSION
    algorithm: str
    variant: str
    spec: dict[str, Any]
    code_ref: str
    code: CodeBlock
    frames: list[Frame]
    nodes: list[TreeNode]
    results: list[Any]
    result: Any
    total_steps: int


class RunLimits(BaseModel):
    max_frames: int = Field(default=5000, ge=1)
    max_bytes: int = Field(default=4 * 1024 * 1024, ge=1)
    max_seconds: float = Field(default=2.0, gt=0)
