"""Web 上传文件的安全落盘边界。"""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from typing import BinaryIO
from uuid import UUID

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


def save_upload(upload: BinaryIO, filename: str | None, owner: UUID) -> Path:
    suffix = extension(filename)
    root = upload_dir()
    limit = upload_limit()
    digest = hashlib.sha256(owner.bytes)
    fd, temporary = tempfile.mkstemp(prefix=".upload-", suffix=suffix, dir=root)
    temporary_path = Path(temporary)
    total = 0
    try:
        with os.fdopen(fd, "wb") as output:
            while True:
                chunk = upload.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > limit:
                    raise ValueError("视频文件超过上传大小限制")
                digest.update(chunk)
                output.write(chunk)
            if not total:
                raise ValueError("上传文件为空")
            output.flush()
            os.fsync(output.fileno())
        destination = root / (digest.hexdigest() + suffix)
        # 不覆盖已有文件，保留修改时间以便同一用户复用转写缓存。
        try:
            os.link(temporary_path, destination)
        except FileExistsError:
            if destination.is_symlink() or not destination.is_file() or destination.stat().st_size != total:
                raise ValueError("已有上传文件状态异常")
        except OSError:
            # 不支持硬链接的文件系统仍可上传。
            destination = temporary_path.with_suffix(suffix)
            os.replace(temporary_path, destination)
        return destination
    finally:
        temporary_path.unlink(missing_ok=True)
