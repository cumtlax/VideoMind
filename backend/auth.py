"""注册、密码校验与 Bearer 访问令牌。"""

import os
import secrets
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Annotated
from uuid import UUID, uuid4

import jwt
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pwdlib import PasswordHash
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    StringConstraints,
    field_validator,
)
from videomind.config import setting
from videomind.storage import accounts

router = APIRouter(prefix="/api/auth", tags=["身份认证"])
bearer = HTTPBearer(auto_error=False)
passwords = PasswordHash.recommended()


@dataclass(frozen=True)
class AuthSettings:
    secret: str = field(repr=False)
    lifetime: int
    dummy_hash: str = field(repr=False)

    @classmethod
    def load(cls):
        secret = os.getenv("VIDEOMIND_JWT_SECRET", "").strip()
        if len(secret.encode()) < 32 or len(set(secret)) < 8:
            raise ValueError("请配置独立随机的 VIDEOMIND_JWT_SECRET，至少 32 字节")
        minutes = setting("JWT_TTL_MINUTES", 30, 1)
        if minutes > 1440:
            raise ValueError("VIDEOMIND_JWT_TTL_MINUTES 最大为 1440")
        return cls(secret, minutes * 60, passwords.hash(secrets.token_urlsafe(32)))

    def issue(self, user_id: UUID) -> str:
        now = int(datetime.now(UTC).timestamp())
        return jwt.encode(
            {
                "sub": str(user_id),
                "iss": "videomind",
                "aud": "videomind-api",
                "iat": now,
                "exp": now + self.lifetime,
                "jti": str(uuid4()),
            },
            self.secret,
            algorithm="HS256",
        )

    def subject(self, token: str) -> tuple[UUID, int]:
        claims = jwt.decode(
            token,
            self.secret,
            algorithms=["HS256"],
            issuer="videomind",
            audience="videomind-api",
            options={"require": ["sub", "iss", "aud", "iat", "exp", "jti"]},
        )
        return UUID(claims["sub"]), claims["exp"]


class Credentials(BaseModel):
    model_config = ConfigDict(extra="forbid")
    username: Annotated[str, StringConstraints(strip_whitespace=True, pattern=r"^[a-zA-Z0-9_一-鿿-]{3,32}$")]
    password: SecretStr = Field(min_length=10, max_length=128)

    @field_validator("username")
    @classmethod
    def normalize(cls, value):
        return value.lower()

    @field_validator("password")
    @classmethod
    def non_blank(cls, value):
        if not value.get_secret_value().strip():
            raise ValueError("密码不能为空")
        return value


class User(BaseModel):
    id: UUID
    username: str


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int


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


@router.post("/register", status_code=201)
def register(data: Credentials) -> User:
    digest = passwords.hash(data.password.get_secret_value())
    user = accounts.register(data.username, digest)
    if not user:
        raise HTTPException(409, "用户名已被使用")
    return User(**user)


@router.post("/login")
def login(data: Credentials, request: Request, response: Response) -> Token:
    auth = request.app.state.auth
    row = accounts.credentials(data.username)
    # 不存在的账户也执行一次密码验证，使用相同的失败响应。
    valid = passwords.verify(data.password.get_secret_value(), row[1] if row else auth.dummy_hash)
    if not row or not valid:
        raise HTTPException(401, "用户名或密码错误", headers={"WWW-Authenticate": "Bearer"})
    response.headers["Cache-Control"] = "no-store"
    return Token(access_token=auth.issue(row[0]), expires_in=auth.lifetime)


@router.get("/me")
def me(user: Viewer) -> User:
    return user
