from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query

from ..core.dependencies import Owned
from ..schemas.learning import NoteDetail, RevisionRequest, VisualizationDetail
from ..services import learning as service

router = APIRouter(prefix="/api", tags=["学习产物"])


@router.get("/visualizations/{visualization_id}", response_model=VisualizationDetail)
def visualization(
    visualization_id: UUID,
    space: Owned,
    revision: Annotated[int | None, Query(ge=1)] = None,
):
    return service.visualization(space, visualization_id, revision)


@router.post("/visualizations/{visualization_id}/revisions", response_model=VisualizationDetail)
def create_revision(visualization_id: UUID, body: RevisionRequest, space: Owned):
    return service.create_revision(space, visualization_id, body)


@router.get("/notes/{note_id}", response_model=NoteDetail)
def note(note_id: UUID, space: Owned):
    return service.note(space, note_id)
