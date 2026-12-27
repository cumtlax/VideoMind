"""按会话授权本地媒体和已发布的生成文件。"""

from pathlib import Path
from urllib.parse import urlsplit
from uuid import UUID

import jwt
from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import FileResponse
from videomind.config import upload_dir
from videomind.storage.accounts import Workspace
from videomind.storage.repositories import TaskRepository

from .auth import Viewer
from .files import ALLOWED_EXTENSIONS

router = APIRouter(prefix="/api/media", tags=["播放与生成文件"])
OUTPUTS = Path("outputs")
FOLDERS = {".md": "notes", ".html": "demos"}


def display(text, artifacts):
    names = []
    for item in artifacts:
        if raw := item.get("file"):
            path = Path(raw)
            text = text.replace(raw, "交互演示" if path.suffix == ".html" else "Markdown 笔记")
            if path.suffix in FOLDERS:
                names.append(path.name)
    return text, names


def checked_file(path, root):
    if (
        not path
        or Path(path).resolve().parent != root.resolve()
        or not Path(path).is_file()
        or Path(path).is_symlink()
    ):
        raise HTTPException(404, "文件不存在")
    return Path(path)


@router.get("/{conversation_id}/files/{turn_id}/{name}")
def artifact(conversation_id: UUID, turn_id: UUID, name: str, user: Viewer):
    for item in Workspace(user.id).files(conversation_id, turn_id):
        if not item.get("file"):
            continue
        path = Path(item["file"])
        if path.name == name and path.suffix in FOLDERS:
            file = checked_file(path, OUTPUTS / FOLDERS[path.suffix])
            return FileResponse(
                file,
                media_type="text/plain",
                filename=path.name,
                headers={
                    "X-Content-Type-Options": "nosniff",
                    "Cache-Control": "private, no-store",
                    "Content-Security-Policy": "sandbox; default-src 'none'",
                },
            )
    raise HTTPException(404, "文件不存在")


@router.post("/{conversation_id}/{video_id}/select")
def select(conversation_id: UUID, video_id: UUID, user: Viewer):
    if not Workspace(user.id).media(conversation_id, video_id):
        raise HTTPException(404, "视频不存在")
    TaskRepository().select_video(conversation_id, video_id)
    return {"current": video_id}


@router.post("/{conversation_id}/{video_id}/play")
def prepare(conversation_id: UUID, video_id: UUID, user: Viewer, request: Request, response: Response):
    row = Workspace(user.id).media(conversation_id, video_id)
    if not row:
        raise HTTPException(404, "视频不存在")
    if row["source_type"] == "ONLINE":
        url = row["source"]
        parts = urlsplit(url)
        if parts.scheme != "https" or parts.netloc not in (
            "www.bilibili.com",
            "www.youtube.com",
            "www.douyin.com",
        ):
            raise HTTPException(400, "该来源无法在网页中播放")
        return {"external": url}
    # video 元素无法传 Bearer。Cookie 只用于媒体读取，有效期不超过登录令牌。
    ticket = jwt.encode(
        {"sub": str(user.id), "exp": request.state.expires, "aud": "videomind-media"},
        request.app.state.auth.secret,
        algorithm="HS256",
    )
    response.set_cookie(
        "vm_media",
        ticket,
        httponly=True,
        samesite="strict",
        secure=request.url.scheme == "https",
        path="/api/media",
    )
    return {"external": None}


@router.delete("/session", status_code=204)
def logout(response: Response):
    response.delete_cookie("vm_media", path="/api/media")


@router.get("/{conversation_id}/{video_id}/stream")
def stream(conversation_id: UUID, video_id: UUID, request: Request):
    try:
        data = jwt.decode(
            request.cookies.get("vm_media", ""),
            request.app.state.auth.secret,
            algorithms=["HS256"],
            audience="videomind-media",
            options={"require": ["exp", "sub", "aud"]},
        )
        owner = UUID(data["sub"])
    except (jwt.InvalidTokenError, ValueError, TypeError, OverflowError):
        raise HTTPException(401, "播放凭证已失效") from None
    row = Workspace(owner).media(conversation_id, video_id)
    if not row or row["source_type"] != "LOCAL":
        raise HTTPException(404, "视频不存在")
    file = checked_file(row["media_path"], upload_dir())
    if file.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(404, "视频不存在")
    return FileResponse(
        file, headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"}
    )
