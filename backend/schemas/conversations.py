from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, StringConstraints
from videomind.generation.visualization import Visualization

from .chat import UsageResponse
from .learning import LearningArtifactRef


class Title(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=64, pattern=r"^[^\x00-\x1f]+$"),
    ]


class Conversation(BaseModel):
    id: UUID
    title: str | None
    created_at: datetime
    updated_at: datetime


class Message(BaseModel):
    upload: Literal["LOCAL", "ONLINE"] | None = None
    video_id: UUID | None = None
    upload_status: str | None = None
    trace_id: str | None = None
    usage: UsageResponse | None = None
    evidence: list
    visualizations: list[Visualization]
    learning_artifacts: list[LearningArtifactRef] = []
    tools: list[dict]
    steps: list[dict]
    task_ids: list[UUID]
    id: UUID
    turn_id: UUID | None
    role: str
    content: str
    status: str
    created_at: datetime


class Video(BaseModel):
    id: UUID
    title: str
    duration_ms: int | None
    status: str
    current: bool
    task_id: UUID
    source_type: str
    current_stage: str | None
    total_parts: int
    completed_parts: int
    parse_ms: int | None = None
    bili_page: int | None = None
    source: str | None = None
    error_message: str | None = None
