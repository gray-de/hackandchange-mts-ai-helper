from datetime import datetime, timezone
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator

from app.validation import normalize_phone


def _as_utc(dt: datetime) -> datetime:
    # SQLite отдаёт naive-время; в БД мы пишем только UTC
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


UTCDatetime = Annotated[datetime, AfterValidator(_as_utc)]


# ---------- отладка ----------
class SourceOut(BaseModel):
    """Фрагмент базы знаний, найденный для ответа (только режим отладки)."""

    chunk_id: str
    doc: str
    path: list[str] = []
    line_start: int
    line_end: int
    score: float | None = None
    used: bool
    text: str | None = None    # сам фрагмент, чтобы в отладке было видно, что нашлось


class DebugInfo(BaseModel):
    mode: str
    products: list[str] = []
    latency_ms: float                      # время всего ответа на стороне API
    timings_ms: dict[str, float] = {}      # этапы ядра: retrieval, generation, total
    tokens: dict[str, int] = {}
    q_last: str | None = None              # поисковые запросы
    q_ctx: str | None = None
    q_user: str | None = None              # из чего собран Q_ctx: реплики клиента
    q_ask: str | None = None               #   и последний вопрос ассистента
    reason: str | None = None              # почему выбран режим
    missing_slots: list[str] = []
    sources: list[SourceOut] = []
    sources_text: list[str] = []           # «файл › заголовок: балл [использован]»
    engine: dict[str, Any] = {}            # остальное из ядра (guard, dense_used, index_mode)


# ---------- сообщения ----------
class MessageCreate(BaseModel):
    """Сообщение клиента: POST /api/sessions/{id}/messages."""

    model_config = ConfigDict(str_strip_whitespace=True)

    message: str = Field(min_length=1, max_length=2000)
    debug: bool = False


class ReplyOut(BaseModel):
    """Ответ консультанта на сообщение клиента."""

    session_id: UUID
    message_id: int               # id реплики консультанта
    text: str
    mode: str
    suggest_lead: bool
    debug: DebugInfo | None = None


# ---------- сессии ----------
class SessionOut(BaseModel):
    session_id: UUID
    created_at: UTCDatetime
    closed_at: UTCDatetime | None = None


class SessionUpdate(BaseModel):
    """PATCH /api/sessions/{id}: диалог можно только закрыть."""

    closed: Literal[True]


class SessionSummary(BaseModel):
    session_id: UUID
    created_at: UTCDatetime
    closed_at: UTCDatetime | None = None
    message_count: int
    lead_id: int | None = None


class MessageOut(BaseModel):
    id: int
    role: str
    content: str
    mode: str | None = None
    latency_ms: float | None = None
    suggest_lead: bool | None = None
    created_at: UTCDatetime
    debug: DebugInfo | None = None


# ---------- заявки ----------
class LeadCreate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    session_id: UUID
    phone: str
    name: str | None = Field(default=None, max_length=255)
    company: str | None = Field(default=None, max_length=255)

    @field_validator("phone")
    @classmethod
    def _check_phone(cls, value: str) -> str:
        phone = normalize_phone(value)
        if phone is None:
            raise ValueError("Неверный номер телефона: укажите российский номер, например +7 999 123-45-67")
        return phone

    @field_validator("name", "company")
    @classmethod
    def _blank_to_none(cls, value: str | None) -> str | None:
        return value or None


class LeadCreated(BaseModel):
    lead_id: int
    summary: str


class LeadOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    session_id: UUID
    name: str | None = None
    phone: str
    company: str | None = None
    summary: str
    created_at: UTCDatetime


class SessionDetail(BaseModel):
    session_id: UUID
    created_at: UTCDatetime
    closed_at: UTCDatetime | None = None
    lead: LeadOut | None = None
    messages: list[MessageOut]
