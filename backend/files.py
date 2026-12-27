"""Web 上传文件的安全落盘边界。"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from uuid import uuid4

from fastapi import UploadFile
from videomind.config import setting, upload_dir

ALLOWED_EXTENSIONS = frozenset({".mp4", ".mkv", ".webm", ".avi", ".mov", ".m4v", ".mts", ".ts"})


def upload_limit() -> int:
    return setting("UPLOAD_MAX_MB", 2048, 1) * 1024 * 1024


def extension(filename: str | None) -> str:
    name = Path(filename or "").name
    suffix = Path(name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError("仅支持 mp4、mkv、webm、avi、mov、m4v、mts 和 ts 视频文件")
    return suffix


def save_upload(upload: UploadFile) -> Path:
    suffix = extension(upload.filename)
    root = upload_dir()
    limit = upload_limit()
    destination = root / f"{uuid4().hex}{suffix}"
    if destination.exists() or destination.is_symlink():
        raise ValueError("无法创建安全的上传文件名")
    fd, temporary = tempfile.mkstemp(prefix=".upload-", suffix=suffix, dir=root)
    temporary_path = Path(temporary)
    total = 0
    try:
        with os.fdopen(fd, "wb") as output:
            while True:
                chunk = upload.file.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > limit:
                    raise ValueError("视频文件超过上传大小限制")
                output.write(chunk)
            if not total:
                raise ValueError("上传文件为空")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary_path, destination)
        return destination
    except Exception:
        temporary_path.unlink(missing_ok=True)
        destination.unlink(missing_ok=True)
        raise
