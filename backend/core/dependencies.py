from typing import Annotated
from uuid import UUID

import jwt
from fastapi import Depends, HTTPException, Query, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from videomind.storage import accounts

from ..schemas.auth import User
from .security import media_owner

bearer = HTTPBearer(auto_error=False)


def unauthorized():
    return HTTPException(401, "登录凭证无效或已过期", headers={"WWW-Authenticate": "Bearer"})


def current_user(
    request: Request, credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]
) -> User:
    if not credentials:
        raise unauthorized()
    try:
        subject, request.state.expires = request.app.state.auth.subject(credentials.credentials)
    except (jwt.InvalidTokenError, ValueError, TypeError, OverflowError):
        raise unauthorized() from None
    user = accounts.web_user(subject)
    if not user:
        raise unauthorized()
    return User(**user)


Viewer = Annotated[User, Depends(current_user)]


def owned_space(user: Viewer, conversation_id: UUID) -> accounts.Workspace:
    space = accounts.Workspace(user.id)
    if not space.owns_conversation(conversation_id):
        raise HTTPException(404, "会话不存在")
    return space


def workspace(user: Viewer):
    return accounts.Workspace(user.id)


Owned = Annotated[accounts.Workspace, Depends(workspace)]
Limit = Annotated[int, Query(ge=1, le=100)]
Offset = Annotated[int, Query(ge=0, le=1_000_000)]


def playback_owner(request: Request) -> UUID:
    try:
        return media_owner(request.app.state.auth, request.cookies.get("vm_media", ""))
    except (jwt.InvalidTokenError, ValueError, TypeError, OverflowError):
        raise HTTPException(401, "播放凭证已失效") from None


PlaybackOwner = Annotated[UUID, Depends(playback_owner)]
