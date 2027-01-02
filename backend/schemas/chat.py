from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from .learning import AskVisualizationContext, LearningArtifactRef


class ProblemChoice(BaseModel):
    visualization_id: UUID
    index: int = Field(ge=0)
    method: int | None = Field(default=None, ge=0)


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    content: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=12000)]
    vision: bool = False
    request_id: UUID | None = None
    video_id: UUID | None = None
    submitted_task_id: UUID | None = None
    visualization_context: AskVisualizationContext | None = None
    problem: ProblemChoice | None = None


class UsageResponse(BaseModel):
    calls: int
    measured: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    duration_ms: int = 0


class AskResponse(BaseModel):
    turn_id: UUID
    answer: str
    status: str
    wait_status: str | None = None
    evidence: list
    learning_artifacts: list[LearningArtifactRef] = []
    visualization_command: dict | None = None
    usage: UsageResponse
