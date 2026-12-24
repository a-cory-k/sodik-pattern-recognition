from datetime import datetime, timezone
from enum import StrEnum
from typing import Optional

from sqlalchemy import Column, JSON
from sqlmodel import Field, Relationship, SQLModel


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class ImageStatus(StrEnum):
    UNANNOTATED = "unannotated"
    IN_PROGRESS = "in_progress"
    ANNOTATED = "annotated"
    IN_REVIEW = "in_review"


class AnnotationSource(StrEnum):
    MODEL = "model"
    HUMAN = "human"


class UserRole(StrEnum):
    ANNOTATOR = "annotator"
    REVIEWER = "reviewer"


class User(SQLModel, table=True):
    __tablename__ = "users"

    id: Optional[int] = Field(default=None, primary_key=True)
    username: str = Field(index=True, unique=True)
    password_hash: str
    role: UserRole = Field(default=UserRole.ANNOTATOR)
    created_at: datetime = Field(default_factory=_utcnow)
    has_completed_tutorial: bool = Field(default=False)


class AuthSession(SQLModel, table=True):
    __tablename__ = "auth_sessions"

    token: str = Field(primary_key=True)
    user_id: int = Field(foreign_key="users.id", index=True)
    created_at: datetime = Field(default_factory=_utcnow)


class ImageRecord(SQLModel, table=True):
    __tablename__ = "images"

    id: Optional[int] = Field(default=None, primary_key=True)
    filename: str = Field(index=True, unique=True)
    width: int
    height: int
    status: ImageStatus = Field(default=ImageStatus.UNANNOTATED)
    annotated_by: Optional[str] = Field(default=None)
    annotated_at: Optional[datetime] = Field(default=None)
    assigned_to: Optional[str] = Field(default=None, index=True)
    # populated for frames extracted from a video import; lets track
    # interpolation order frames and know which video they came from
    video_name: Optional[str] = Field(default=None, index=True)
    frame_index: Optional[int] = Field(default=None)

    annotations: list["AnnotationRecord"] = Relationship(
        back_populates="image",
        sa_relationship_kwargs={"cascade": "all, delete-orphan"},
    )


class AnnotationRecord(SQLModel, table=True):
    __tablename__ = "annotations"

    id: Optional[int] = Field(default=None, primary_key=True)
    image_id: int = Field(foreign_key="images.id", index=True)
    track_id: int
    category_name: str
    # list of [x, y] float pairs, in original-image pixel coordinates
    polygon: list[list[float]] = Field(sa_column=Column(JSON))
    is_garbage: bool = Field(default=False)
    score: Optional[float] = Field(default=None)
    # full per-class softmax distribution from the type classifier at
    # prediction time ({category_name: probability, ...}), not just the
    # winning score -- lets the top1-vs-top2 margin be checked after the
    # fact (a close race is a much more honest uncertainty signal than a
    # single softmax number, which cross-entropy training pushes toward
    # extremes regardless of how ambiguous the input actually was). None
    # for human-drawn annotations and anything saved before this field
    # existed.
    all_scores: Optional[dict] = Field(default=None, sa_column=Column(JSON))
    source: AnnotationSource = Field(default=AnnotationSource.HUMAN)
    created_at: datetime = Field(default_factory=_utcnow)
    updated_at: datetime = Field(default_factory=_utcnow)

    image: Optional[ImageRecord] = Relationship(back_populates="annotations")
