import os
import secrets
from dataclasses import dataclass, field
from datetime import UTC, datetime
from uuid import UUID, uuid4

import jwt
from pwdlib import PasswordHash
from videomind.config import setting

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


def issue_media_ticket(auth: AuthSettings, owner: UUID, expires: int):
    return jwt.encode(
        {"sub": str(owner), "exp": expires, "aud": "videomind-media"}, auth.secret, algorithm="HS256"
    )


def media_owner(auth: AuthSettings, token: str) -> UUID:
    claims = jwt.decode(
        token,
        auth.secret,
        algorithms=["HS256"],
        audience="videomind-media",
        options={"require": ["exp", "sub", "aud"]},
    )
    return UUID(claims["sub"])
