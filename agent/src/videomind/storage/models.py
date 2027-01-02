"""存储层使用的轻量数据对象。"""

from dataclasses import dataclass
from datetime import datetime
from uuid import UUID


@dataclass(frozen=True)
class SegmentDraft:
    segment_type: str
    start_ms: int
    end_ms: int
    content: str
    confidence: float | None = None
    frame_path: str | None = None
    is_generated: bool = False
    metadata: dict | None = None


@dataclass(frozen=True)
class SessionVideo:
    id: UUID
    title: str
    duration_ms: int | None
    task_id: UUID
    status: str
    current_stage: str | None
    error_message: str | None
    source_type: str
    current: bool
    parse_ms: int | None = None
    bili_page: int | None = None
    source: str | None = None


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
    trace_id: UUID | None = None
