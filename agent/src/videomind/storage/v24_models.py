"""v24 存储层使用的轻量数据对象。"""

from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID


@dataclass(frozen=True)
class SessionVideo:
    id: UUID
    title: str
    duration_ms: int | None
    task_id: UUID
    status: str
    current_stage: str | None
    total_parts: int
    completed_parts: int
    error_message: str | None
    coverage: list
    source_type: str
    current: bool


@dataclass(frozen=True)
class VideoRecord:
    id: UUID
    source: str
    source_type: str
    title: str
    media_path: str | None
    duration_ms: int | None


@dataclass(frozen=True)
class TaskProgress:
    id: UUID
    video_id: UUID
    status: str
    current_stage: str | None
    total_parts: int
    completed_parts: int
    updated_at: datetime


@dataclass(frozen=True)
class TaskDetails:
    id: UUID
    video_id: UUID
    conversation_id: UUID | None
    status: str
    generation: int
    delivery_state: str
    source: str
    source_type: str
    media_path: str | None
    config_fingerprint: str


@dataclass(frozen=True)
class MessageRecord:
    id: UUID
    conversation_id: UUID
    role: str
    content: str
    status: str
    video_id: UUID | None
    task_id: UUID | None


JSONValue = dict[str, Any] | list[Any]
