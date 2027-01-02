from uuid import UUID

from fastapi import APIRouter

from ..core.dependencies import Owned
from ..schemas.learning import NoteDetail, RunRequest, VisualizationDetail
from ..services import learning as service

router = APIRouter(prefix="/api", tags=["学习产物"])


@router.get("/visualizations/{visualization_id}", response_model=VisualizationDetail)
def visualization(visualization_id: UUID, space: Owned):
    return service.visualization(space, visualization_id)


@router.post("/visualizations/{visualization_id}/run", response_model=VisualizationDetail)
def run(visualization_id: UUID, body: RunRequest, space: Owned):
    return service.visualization(space, visualization_id, body.example)


@router.get("/notes/{note_id}", response_model=NoteDetail)
def note(note_id: UUID, space: Owned):
    return service.note(space, note_id)
