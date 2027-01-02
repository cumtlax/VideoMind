from typing import Any, Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


from videomind.learning.sandbox import MAX_INPUT

Example = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_INPUT)]


class AskVisualizationContext(BaseModel):
    """提问时冻结的演示引用：输入、解法与步骤。"""

    model_config = ConfigDict(extra="forbid")
    visualization_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]
    example: Example | None = None
    step: Annotated[int, Field(ge=0)]
    method: Annotated[int, Field(ge=0)] = 0


class LearningArtifactRef(BaseModel):
    type: Literal["visualization", "note"]
    id: str
    title: str | None = None
    source_label: str | None = None
    video_id: str | None = None


class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    example: Example


class VisualizationDetail(BaseModel):
    visualization_id: str
    example: str | None = None
    schema_version: int
    engine_version: str
    algorithm: str
    variant: str
    spec: dict
    code: dict
    frames: list[dict]
    alternatives: list[dict] = Field(default_factory=list)
    result: Any = None
    total_steps: int
    title: str | None = None
    source_label: str | None = None
    source_refs: list = Field(default_factory=list)
    created_at: str | None = None


class NoteDetail(BaseModel):
    id: str
    title: str
    content: str
    references: list = Field(default_factory=list)
    version: int
    created_at: str | None = None
    source_label: str | None = None
    turn_id: str | None = None
