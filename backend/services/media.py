from pathlib import Path
from uuid import UUID

from videomind.config import upload_dir
from videomind.storage.accounts import Workspace
from videomind.storage.repositories import TaskRepository
from videomind.video.online import is_bilibili_source

from ..core.exceptions import ServiceError
from ..core.files import ALLOWED_EXTENSIONS


def checked_file(path, root):
    if (
        not path
        or Path(path).resolve().parent != root.resolve()
        or not Path(path).is_file()
        or Path(path).is_symlink()
    ):
        raise ServiceError(404, "文件不存在")
    return Path(path)


def select(space: Workspace, conversation_id: UUID, video_id: UUID):
    if not space.media(conversation_id, video_id):
        raise ServiceError(404, "视频不存在")
    TaskRepository().select_video(conversation_id, video_id)


def external_url(space: Workspace, conversation_id: UUID, video_id: UUID) -> str | None:
    row = space.media(conversation_id, video_id)
    if not row:
        raise ServiceError(404, "视频不存在")
    if row["source_type"] == "ONLINE":
        url = row["source"]
        # 历史非 B 站来源只保留原消息与已有资料，不再提供外部播放。
        if not is_bilibili_source(url):
            raise ServiceError(400, "该来源无法在网页中播放")
        return url

    return None


def stream_path(owner: UUID, conversation_id: UUID, video_id: UUID) -> Path:
    row = Workspace(owner).media(conversation_id, video_id)
    if not row or row["source_type"] != "LOCAL":
        raise ServiceError(404, "视频不存在")
    file = checked_file(row["media_path"], upload_dir())
    if file.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ServiceError(404, "视频不存在")

    return file
