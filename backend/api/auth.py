from fastapi import APIRouter, Request, Response

from ..core.dependencies import Viewer
from ..schemas.auth import Credentials, Token, User
from ..services import auth

router = APIRouter(prefix="/api/auth", tags=["身份认证"])


@router.post("/register", status_code=201)
def register(data: Credentials) -> User:
    return auth.register(data)


@router.post("/login")
def login(data: Credentials, request: Request, response: Response) -> Token:
    token = auth.login(data, request.app.state.auth)
    response.headers["Cache-Control"] = "no-store"
    return token


@router.get("/me")
def me(user: Viewer) -> User:
    return user
