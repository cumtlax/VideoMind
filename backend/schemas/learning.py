from typing import Any, Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


class AskVisualizationContext(BaseModel):
    """提问时冻结的演示引用：视频版本、修订与步骤。"""

    model_config = ConfigDict(extra="forbid")
    visualization_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]
    revision: Annotated[int, Field(ge=1)]
    step: Annotated[int, Field(ge=0)]


class LearningArtifactRef(BaseModel):
    type: Literal["visualization", "note"]
    id: str
    revision: int
    title: str | None = None
    source_label: str | None = None
    video_id: str | None = None


class RevisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    base_revision: Annotated[int, Field(ge=1)]
    input: dict[str, Any]
    request_id: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)
    ]


class VisualizationDetail(BaseModel):
    visualization_id: str
    revision: int
    latest_revision: int
    revisions: list[dict] = Field(default_factory=list)
    schema_version: int
    engine_version: str
    algorithm: str
    variant: str
    spec: dict
    code_ref: str
    code: dict
    frames: list[dict]
    nodes: list[dict] = Field(default_factory=list)
    results: list = Field(default_factory=list)
    result: Any = None
    total_steps: int
    title: str | None = None
    source_label: str | None = None
    source_refs: list = Field(default_factory=list)
    created_at: str | None = None
    request_id: str | None = None
    base_revision: int | None = None


class NoteDetail(BaseModel):
    id: str
    title: str
    content: str
    references: list = Field(default_factory=list)
    version: int
    created_at: str | None = None
    source_label: str | None = None
    turn_id: str | None = None
