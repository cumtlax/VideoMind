from videomind.storage import accounts

from ..core.exceptions import ServiceError
from ..core.security import AuthSettings, passwords
from ..schemas.auth import Credentials, Token, User


def register(data: Credentials) -> User:
    digest = passwords.hash(data.password.get_secret_value())
    user = accounts.register(data.username, digest)
    if not user:
        raise ServiceError(409, "用户名已被使用")
    return User(**user)


def login(data: Credentials, auth: AuthSettings) -> Token:
    row = accounts.credentials(data.username)
    # 不存在的账户也执行一次密码验证，使用相同的失败响应。
    valid = passwords.verify(data.password.get_secret_value(), row[1] if row else auth.dummy_hash)
    if not row or not valid:
        raise ServiceError(401, "用户名或密码错误", headers={"WWW-Authenticate": "Bearer"})
    return Token(access_token=auth.issue(row[0]), expires_in=auth.lifetime)
