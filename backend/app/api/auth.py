"""Authentication endpoints using PyJWT and HttpOnly cookies."""

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, Field

from backend.app.api.dependencies import (
    get_auth_service,
    rate_limit_auth,
    require_authenticated_user,
)
from backend.app.services.auth_service import (
    AuthConfigurationError,
    AuthService,
    AuthenticatedUser,
    InvalidCredentialsError,
)
from backend.app.services.rate_limiter import get_client_ip

router = APIRouter(prefix="/api/auth", tags=["Authentication"])


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=64)
    password: str = Field(..., min_length=1, max_length=256)


class LoginResponse(BaseModel):
    authenticated: bool
    user: dict
    expires_in_seconds: int


@router.post("/login", response_model=LoginResponse)
def login(
    payload: LoginRequest,
    request: Request,
    response: Response,
    _: None = Depends(rate_limit_auth),
    auth_svc: AuthService = Depends(get_auth_service),
):
    """Verify credentials and issue a signed expiring PyJWT inside an HttpOnly cookie."""
    cfg = auth_svc.settings
    client_ip = get_client_ip(request, cfg.TRUST_PROXY_HEADERS)
    try:
        user = auth_svc.authenticate(
            username=payload.username,
            password=payload.password,
            client_ip=client_ip,
        )
        token, ttl = auth_svc.create_access_token(user)
    except InvalidCredentialsError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
        ) from exc
    except AuthConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication service configuration error.",
        ) from exc

    samesite_val = (cfg.AUTH_COOKIE_SAMESITE or "lax").lower()
    if samesite_val not in {"lax", "strict", "none"}:
        samesite_val = "lax"
    secure_flag = True if samesite_val == "none" else cfg.cookie_secure

    response.set_cookie(
        key=cfg.AUTH_COOKIE_NAME,
        value=token,
        max_age=ttl,
        expires=ttl,
        path="/",
        httponly=True,
        secure=secure_flag,
        samesite=samesite_val,
    )
    return LoginResponse(
        authenticated=True,
        user=user,
        expires_in_seconds=ttl,
    )


@router.post("/logout")
def logout(
    response: Response,
    user: AuthenticatedUser = Depends(require_authenticated_user),
    auth_svc: AuthService = Depends(get_auth_service),
):
    """Revoke the current JWT session and clear the HttpOnly cookie."""
    cfg = auth_svc.settings
    auth_svc.revoke_token(jti=user.jti, exp=user.exp, actor=user.username)
    response.delete_cookie(
        key=cfg.AUTH_COOKIE_NAME,
        path="/",
        httponly=True,
        secure=cfg.cookie_secure,
        samesite=(cfg.AUTH_COOKIE_SAMESITE or "lax").lower(),
    )
    return {"authenticated": False, "logged_out": True}


@router.get("/me")
def get_current_session(
    user: AuthenticatedUser = Depends(require_authenticated_user),
):
    """Return the currently authenticated user profile from the verified session."""
    return {
        "authenticated": True,
        "user": {
            "user_id": user.user_id,
            "username": user.username,
            "role": user.role.value,
        },
        "expires_at": user.exp,
    }
