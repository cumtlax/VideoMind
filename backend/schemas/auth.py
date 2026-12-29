from typing import Annotated
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    SecretStr,
    StringConstraints,
    field_validator,
)


class Credentials(BaseModel):
    model_config = ConfigDict(extra="forbid")
    username: Annotated[
        str, StringConstraints(strip_whitespace=True, pattern=r"^[a-zA-Z0-9_一-鿿-]{3,32}$")
    ]
    password: SecretStr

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
