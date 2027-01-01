"""学习产物（演示版本、改例、笔记）接口服务，错误码统一映射。"""

from uuid import UUID

from videomind.storage import learning as store
from videomind.storage.accounts import Workspace

from ..core.exceptions import ServiceError


def _run(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except store.ArtifactMissing as exc:
        raise ServiceError(404, str(exc)) from None
    except store.ArtifactInvalid as exc:
        raise ServiceError(422, str(exc)) from None
    except store.ArtifactConflict as exc:
        raise ServiceError(409, str(exc)) from None


def validate_context(conversation_id: UUID, context) -> dict:
    detail = _run(store.visualization_detail, context.visualization_id, context.revision)
    if detail.get("conversation_id") != str(conversation_id):
        raise ServiceError(404, "演示不存在")
    if context.step > int(detail.get("total_steps", 0)):
        raise ServiceError(422, "引用的演示步骤超出范围")
    return detail


def visualization(space: Workspace, visualization_id: UUID, revision: int | None = None) -> dict:
    return _run(store.visualization_detail, visualization_id, revision, owner=space.owner)


def create_revision(space: Workspace, visualization_id: UUID, body) -> dict:
    return _run(
        store.create_revision,
        visualization_id,
        body.base_revision,
        body.input,
        body.request_id,
        owner=space.owner,
    )


def note(space: Workspace, note_id: UUID) -> dict:
    return _run(store.note_detail, note_id, owner=space.owner)
