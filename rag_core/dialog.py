"""Разбор истории диалога из одной строки (спецификация, раздел 9).

Пример входа:
    Пользователь: У нас завод.
    Ассистент: Какая у вас ценовая категория?
    Пользователь: Кажется, четвёртая.

Маркеры клиента: Пользователь:, Клиент:, User:
Маркеры ассистента: Ассистент:, Бот:, Консультант:, Assistant:
Без маркеров вся строка - одна реплика клиента.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

CLIENT_RE = re.compile(r"^\s*(?:Пользователь|Клиент|User)\s*:\s*", re.IGNORECASE)
ASSISTANT_RE = re.compile(r"^\s*(?:Ассистент|Бот|Консультант|Assistant)\s*:\s*", re.IGNORECASE)
CTX_LIMIT = 800
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass(frozen=True)
class Message:
    role: str      # 'user' | 'assistant'
    content: str


def parse(question: str) -> list[Message]:
    text = (question or "").replace("\r\n", "\n")
    lines = text.split("\n")
    has_markers = any(CLIENT_RE.match(line) or ASSISTANT_RE.match(line) for line in lines)
    if not has_markers:
        return [Message("user", text.strip())] if text.strip() else []

    messages: list[Message] = []
    role = "user"          # текст до первого маркера считаем репликой клиента
    buffer: list[str] = []

    def push() -> None:
        content = "\n".join(buffer).strip()
        if content:
            messages.append(Message(role, content))

    for line in lines:
        client = CLIENT_RE.match(line)
        assistant = ASSISTANT_RE.match(line)
        if client or assistant:
            push()
            buffer = []
            role = "user" if client else "assistant"
            line = line[(client or assistant).end():]
        buffer.append(line)
    push()
    return messages


def last_user(messages: list[Message]) -> str:
    for m in reversed(messages):
        if m.role == "user":
            return m.content
    return ""


def user_text(messages: list[Message]) -> str:
    return "\n".join(m.content for m in messages if m.role == "user")


def ctx_parts(messages: list[Message]) -> tuple[str, str]:
    """Части Q_ctx по отдельности: реплики клиента и последний вопрос ассистента."""
    question = ""
    for m in reversed(messages):
        if m.role == "assistant":
            sentences = [s.strip() for s in SENTENCE_RE.split(m.content) if s.strip()]
            asked = [s for s in sentences if s.endswith("?")]
            question = asked[-1] if asked else ""
            break
    return user_text(messages), question


def ctx_query(messages: list[Message]) -> str:
    """Q_ctx: все реплики клиента и последний вопрос ассистента (до 800 символов)."""
    replies, question = ctx_parts(messages)
    text = replies + (f"\n{question}" if question else "")
    return text[-CTX_LIMIT:]


def limit_history(messages: list[Message], limit: int) -> list[Message]:
    """Для веба: только последние limit сообщений. limit=0 - без ограничения."""
    return messages[-limit:] if limit else messages
