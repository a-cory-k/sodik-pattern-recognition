import hashlib
import os
import secrets
from datetime import datetime, timezone

from fastapi import Depends, Header, HTTPException
from sqlmodel import Session

from app.db import engine
from app.models import AuthSession, User, UserRole

PBKDF2_ITERATIONS = 200_000


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, PBKDF2_ITERATIONS)
    return f"{salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    salt_hex, digest_hex = stored.split("$")
    salt = bytes.fromhex(salt_hex)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, PBKDF2_ITERATIONS)
    return secrets.compare_digest(digest.hex(), digest_hex)


def issue_token(user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    with Session(engine) as session:
        session.add(AuthSession(token=token, user_id=user_id, created_at=datetime.now(timezone.utc)))
        session.commit()
    return token


def get_current_user(authorization: str | None = Header(default=None)) -> User:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "missing bearer token")
    token = authorization.removeprefix("Bearer ").strip()
    with Session(engine) as session:
        auth_session = session.get(AuthSession, token)
        if auth_session is None:
            raise HTTPException(401, "invalid or expired token")
        user = session.get(User, auth_session.user_id)
        if user is None:
            raise HTTPException(401, "user not found")
        session.expunge(user)
        return user


def require_reviewer(user: User = Depends(get_current_user)) -> User:
    if user.role != UserRole.REVIEWER:
        raise HTTPException(403, "reviewer role required")
    return user
