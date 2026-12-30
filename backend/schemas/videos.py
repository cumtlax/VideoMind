from datetime import datetime
from uuid import UUID

from pydantic import AnyHttpUrl, BaseModel, ConfigDict


class URLSource(BaseModel):
    model_config = ConfigDict(extra="forbid")
    conversation_id: UUID
    url: AnyHttpUrl


class VideoListItem(BaseModel):
    video_id: UUID
    task_id: UUID
    title: str
    source_type: str
    duration_ms: int | None
    status: str
    current_stage: str | None
    total_parts: int
    completed_parts: int
    progress: float
    error_message: str | None
    created_at: datetime
    updated_at: datetime
    parse_ms: int | None = None


class VideoInfo(VideoListItem):
    message: str | None = None
