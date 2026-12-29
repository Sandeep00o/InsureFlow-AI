"""Lightweight PyJWT authentication, scrypt password hashing, and RBAC service."""

import argparse
import base64
from datetime import datetime, timezone
from enum import Enum
import getpass
import hashlib
import hmac
import logging
import os
import re
import secrets
import uuid

import jwt
from pydantic import BaseModel

from backend.app.config import Settings, get_settings
from backend.app.database.database import db_session, init_db, record_audit_event, utc_now_iso

logger = logging.getLogger(__name__)

JWT_ALGORITHM = "HS256"
_DEV_EPHEMERAL_SECRET: str = secrets.token_urlsafe(48)
_USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,64}$")


class UserRole(str, Enum):
    ADMIN = "admin"
    REVIEWER = "reviewer"
    VIEWER = "viewer"


class AuthError(RuntimeError):
    """Base authentication/authorization failure."""


class AuthConfigurationError(AuthError):
    """Raised when production authentication secret configuration is missing."""


class InvalidCredentialsError(AuthError):
    """Raised when username or password verification fails."""


class TokenValidationError(AuthError):
    """Raised when a JWT is missing, malformed, expired, or revoked."""


class AuthenticatedUser(BaseModel):
    user_id: str
    username: str
    role: UserRole
    jti: str | None = None
    exp: int | None = None
    auth_scheme: str = "cookie"


def hash_password(password: str, min_length: int = 8) -> str:
    """Hash a password with per-user random salt using stdlib scrypt."""
    if not isinstance(password, str) or len(password) < min_length:
        raise ValueError(f"Password must be at least {min_length} characters long.")
    salt = os.urandom(16)
    n, r, p = 16384, 8, 1
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=32)
    salt_b64 = base64.urlsafe_b64encode(salt).decode("ascii")
    dk_b64 = base64.urlsafe_b64encode(dk).decode("ascii")
    return f"scrypt${n}${r}${p}${salt_b64}${dk_b64}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify plaintext password against stored scrypt hash in constant time."""
    if not password or not stored_hash:
        return False
    try:
        parts = stored_hash.split("$")
        if len(parts) != 6 or parts[0] != "scrypt":
            return False
        n, r, p = int(parts[1]), int(parts[2]), int(parts[3])
        salt = base64.urlsafe_b64decode(parts[4].encode("ascii"))
        expected_dk = base64.urlsafe_b64decode(parts[5].encode("ascii"))
        candidate_dk = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=n,
            r=r,
            p=p,
            dklen=len(expected_dk),
        )
        return hmac.compare_digest(candidate_dk, expected_dk)
    except Exception:
        return False


class AuthService:
    """Manages SQLite user credentials, PyJWT tokens, revocation, and bootstrap provisioning."""

    def __init__(self, settings: Settings | None = None, db_path: str | None = None) -> None:
        self.settings = settings or get_settings()
        self.db_path = db_path

    def _signing_secret(self) -> str:
        configured = (self.settings.AUTH_SECRET_KEY or "").strip()
        if configured:
            if len(configured) < 16:
                raise AuthConfigurationError(
                    "AUTH_SECRET_KEY must be at least 16 characters long."
                )
            return configured
        if self.settings.is_production:
            raise AuthConfigurationError(
                "AUTH_SECRET_KEY environment variable is required when APP_ENV=production."
            )
        return _DEV_EPHEMERAL_SECRET

    def create_user(
        self,
        username: str,
        password: str,
        role: UserRole | str = UserRole.REVIEWER,
        min_password_length: int = 8,
    ) -> dict:
        clean_user = (username or "").strip()
        if not _USERNAME_RE.match(clean_user):
            raise ValueError(
                "Username must be 3-64 characters of letters, digits, '.', '_', or '-'."
            )
        resolved_role = UserRole(role)
        pw_hash = hash_password(password, min_length=min_password_length)
        user_id = str(uuid.uuid4())
        now = utc_now_iso()

        with db_session(self.db_path) as conn:
            existing = conn.execute(
                "SELECT user_id FROM users WHERE LOWER(username) = LOWER(?)",
                (clean_user,),
            ).fetchone()
            if existing:
                raise ValueError(f"User '{clean_user}' already exists.")
            conn.execute(
                """
                INSERT INTO users (user_id, username, password_hash, role, is_active, created_at, updated_at)
                VALUES (?, ?, ?, ?, 1, ?, ?)
                """,
                (user_id, clean_user, pw_hash, resolved_role.value, now, now),
            )
            record_audit_event(
                conn,
                event_type="user_created",
                entity_type="user",
                entity_id=user_id,
                actor="system",
                details={"username": clean_user, "role": resolved_role.value},
            )
        return {"user_id": user_id, "username": clean_user, "role": resolved_role.value}

    def bootstrap_admin_from_env(self) -> dict | None:
        """Idempotently provision initial admin account from environment variables without logging secrets."""
        username = (self.settings.AUTH_BOOTSTRAP_ADMIN_USERNAME or "").strip()
        password = self.settings.AUTH_BOOTSTRAP_ADMIN_PASSWORD or ""
        if not username and not password:
            return None
        if not username or not password:
            logger.warning(
                "Partial admin bootstrap env configuration detected; set both AUTH_BOOTSTRAP_ADMIN_USERNAME and AUTH_BOOTSTRAP_ADMIN_PASSWORD."
            )
            return None

        with db_session(self.db_path) as conn:
            existing = conn.execute(
                "SELECT user_id, username, role FROM users WHERE LOWER(username) = LOWER(?)",
                (username,),
            ).fetchone()
            if existing:
                return dict(existing)

        created = self.create_user(
            username=username,
            password=password,
            role=UserRole.ADMIN,
        )
        logger.info("Bootstrapped initial admin user '%s'.", created["username"])
        return created

    def authenticate(self, username: str, password: str, client_ip: str = "unknown") -> dict:
        clean_user = (username or "").strip()
        with db_session(self.db_path) as conn:
            row = conn.execute(
                "SELECT user_id, username, password_hash, role, is_active FROM users WHERE LOWER(username) = LOWER(?)",
                (clean_user,),
            ).fetchone()

            if not row or not row["is_active"] or not verify_password(password, row["password_hash"]):
                record_audit_event(
                    conn,
                    event_type="auth_login_failure",
                    entity_type="auth",
                    entity_id=clean_user or "unknown",
                    actor=clean_user or "anonymous",
                    details={"client_ip": client_ip},
                )
                raise InvalidCredentialsError("Invalid username or password.")

            record_audit_event(
                conn,
                event_type="auth_login_success",
                entity_type="auth",
                entity_id=row["user_id"],
                actor=row["username"],
                details={"role": row["role"], "client_ip": client_ip},
            )
            return {
                "user_id": row["user_id"],
                "username": row["username"],
                "role": row["role"],
            }

    def create_access_token(
        self,
        user: dict,
        expires_in_seconds: int | None = None,
    ) -> tuple[str, int]:
        ttl = (
            int(expires_in_seconds)
            if expires_in_seconds is not None
            else max(60, int(self.settings.AUTH_TOKEN_TTL_MINUTES) * 60)
        )
        now_ts = int(datetime.now(timezone.utc).timestamp())
        exp_ts = now_ts + ttl
        payload = {
            "sub": str(user["user_id"]),
            "username": str(user["username"]),
            "role": str(user["role"]),
            "jti": str(uuid.uuid4()),
            "iat": now_ts,
            "exp": exp_ts,
        }
        token = jwt.encode(payload, self._signing_secret(), algorithm=JWT_ALGORITHM)
        return token, ttl

    def verify_access_token(self, token: str, auth_scheme: str = "cookie") -> AuthenticatedUser:
        if not token or not token.strip():
            raise TokenValidationError("Missing authentication token.")
        try:
            claims = jwt.decode(
                token.strip(),
                self._signing_secret(),
                algorithms=[JWT_ALGORITHM],
                options={"require": ["exp", "sub", "username", "role", "jti"]},
            )
        except jwt.ExpiredSignatureError as exc:
            raise TokenValidationError("Authentication session has expired.") from exc
        except jwt.InvalidTokenError as exc:
            raise TokenValidationError("Invalid authentication token.") from exc

        jti = str(claims["jti"])
        user_id = str(claims["sub"])
        with db_session(self.db_path) as conn:
            revoked = conn.execute(
                "SELECT 1 FROM revoked_tokens WHERE jti = ?",
                (jti,),
            ).fetchone()
            if revoked:
                raise TokenValidationError("Authentication session has been revoked.")

            row = conn.execute(
                "SELECT user_id, username, role, is_active FROM users WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            if not row or not row["is_active"]:
                raise TokenValidationError("Authenticated account is inactive or no longer exists.")

            return AuthenticatedUser(
                user_id=row["user_id"],
                username=row["username"],
                role=UserRole(row["role"]),
                jti=jti,
                exp=int(claims["exp"]),
                auth_scheme=auth_scheme,
            )

    def revoke_token(self, jti: str | None, exp: int | None, actor: str = "user") -> None:
        if not jti:
            return
        now_ts = int(datetime.now(timezone.utc).timestamp())
        exp_ts = int(exp or (now_ts + 3600))
        with db_session(self.db_path) as conn:
            conn.execute("DELETE FROM revoked_tokens WHERE expires_at < ?", (now_ts,))
            conn.execute(
                """
                INSERT OR IGNORE INTO revoked_tokens (jti, expires_at, revoked_at)
                VALUES (?, ?, ?)
                """,
                (jti, exp_ts, utc_now_iso()),
            )
            record_audit_event(
                conn,
                event_type="auth_logout",
                entity_type="auth",
                entity_id=jti,
                actor=actor,
                details={},
            )


def _cli_main() -> None:
    parser = argparse.ArgumentParser(description="Provision or inspect InsureFlow AI users securely.")
    parser.add_argument("--username", required=True, help="Account username (3-64 alphanumeric/._- chars)")
    parser.add_argument(
        "--role",
        choices=[r.value for r in UserRole],
        default=UserRole.ADMIN.value,
        help="Account role (default: admin)",
    )
    args = parser.parse_args()

    cfg = get_settings()
    cfg.ensure_directories()
    init_db(cfg.sqlite_path)
    password = os.environ.get("INSUREFLOW_BOOTSTRAP_PASSWORD") or getpass.getpass("Password (min 8 chars): ")
    svc = AuthService(settings=cfg, db_path=cfg.sqlite_path)
    created = svc.create_user(username=args.username, password=password, role=args.role)
    print(f"Created user '{created['username']}' with role '{created['role']}' (id={created['user_id']}).")


if __name__ == "__main__":
    _cli_main()
