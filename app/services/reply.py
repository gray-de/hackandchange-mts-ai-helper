"""Преобразование ответа ядра (engine.Reply) в данные для API и БД.

Модуль без зависимостей от FastAPI и БД: его легко проверять отдельно.
"""
import json
from typing import Any


def _json_default(value: Any) -> Any:
    try:
        return float(value)  # числа numpy
    except (TypeError, ValueError):
        return str(value)


def jsonable(value: Any) -> Any:
    """Гарантирует, что значение можно записать в JSON-колонку."""
    return json.loads(json.dumps(value, ensure_ascii=False, default=_json_default))


_KNOWN_DEBUG_KEYS = {
    "q_last", "q_ctx", "q_user", "q_ask", "reason", "missing_slots",
    "sources", "products", "timings_ms",
}


def build_debug(reply: Any, latency_ms: float) -> dict:
    """Собирает отладочные данные ответа: режим, продукты, время, запросы, источники."""
    raw = dict(reply.debug or {})
    sources = [
        {
            "chunk_id": s.chunk_id,
            "doc": s.doc,
            "path": list(s.path),
            "line_start": s.line_start,
            "line_end": s.line_end,
            "score": s.score,
            "used": s.used,
            "text": getattr(s, "text", ""),
        }
        for s in reply.sources
    ]
    return jsonable(
        {
            "mode": reply.mode,
            "products": list(reply.products),
            "latency_ms": latency_ms,
            "timings_ms": dict(reply.timings_ms),
            "tokens": dict(reply.tokens or {}),
            "q_last": raw.get("q_last"),
            "q_ctx": raw.get("q_ctx"),
            "q_user": raw.get("q_user"),
            "q_ask": raw.get("q_ask"),
            "reason": raw.get("reason"),
            "missing_slots": [str(x) for x in raw.get("missing_slots") or []],
            "sources": sources,
            "sources_text": [str(x) for x in raw.get("sources") or []],
            "engine": {k: v for k, v in raw.items() if k not in _KNOWN_DEBUG_KEYS},
        }
    )
