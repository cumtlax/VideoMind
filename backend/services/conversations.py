from uuid import UUID

from filelock import Timeout
from videomind.storage.accounts import Workspace
from videomind.video.online import canonical_url

from ..core.exceptions import ServiceError
from ..schemas.conversations import Title
from .chat import stored_usage, visualizations
from .media import display


def require_owned(result):
    if result is None or result is False:
        raise ServiceError(404, "会话不存在")
    return result


def create(space: Workspace, body: Title):
    return space.create(body.title)


def conversations(space: Workspace, limit: int, offset: int):
    return space.conversations(limit, offset)


def get(space: Workspace, conversation_id: UUID):
    return require_owned(space.get(conversation_id))


def rename(space: Workspace, conversation_id: UUID, body: Title):
    return require_owned(space.rename(conversation_id, body.title))


def delete(space: Workspace, conversation_id: UUID):
    require_owned(space.get(conversation_id))
    try:
        require_owned(space.delete(conversation_id))
    except Timeout:
        raise ServiceError(409, "会话正在生成回答，完成后可删除。") from None


def messages(space: Workspace, conversation_id: UUID, limit: int, offset: int):
    rows = require_owned(space.messages(conversation_id, limit, offset))
    for row in rows:
        targets = row.pop("targets") or {}
        task = row.pop("task_id")
        row["task_ids"] = list(targets.values()) or ([task] if task else [])
        artifacts = row.pop("artifacts")
        upload = artifacts[0].get("upload") if artifacts and row["role"] == "USER" else None
        if upload in ("LOCAL", "ONLINE"):
            row["upload"] = upload
            row["trace_id"] = artifacts[0].get("trace_id") or row.get("trace_id")
            if upload == "ONLINE":
                try:
                    row["content"] = canonical_url(row["content"])
                except ValueError:
                    row["content"] = "在线视频"
        else:
            row.pop("upload_status", None)
        row["content"], row["files"] = display(row["content"], artifacts)
        row["usage"] = stored_usage(artifacts)
        row["visualizations"] = visualizations(artifacts)
        execution = next((item for item in artifacts if "steps" in item), {})
        row["steps"] = execution.get("steps", [])
        row["trace_id"] = execution.get("trace_id") or row.get("trace_id")
        row["tools"] = [
            {"tool": item["tool"], "action": item.get("action")} for item in artifacts if item.get("tool")
        ]
    return rows


def videos(space: Workspace, conversation_id: UUID):
    return require_owned(space.videos(conversation_id))
