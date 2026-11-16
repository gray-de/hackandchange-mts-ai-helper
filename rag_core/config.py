"""Настройки ядра.

Все значения читаются из переменных окружения. Если переменная не задана,
берётся значение по умолчанию из спецификации (раздел 14).
Ключи API никогда не печатаются в лог.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent


def _text(*names: str, default: str = "") -> str:
    """Первое непустое значение из списка переменных окружения."""
    for name in names:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return default


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        log.warning("%s: ожидалось целое число, беру %s", name, default)
        return default


def _float(name: str, default: float | None) -> float | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        log.warning("%s: ожидалось число, беру %s", name, default)
        return default


def _flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw not in ("0", "false", "no", "off")


def _json_dict(name: str) -> dict:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        log.warning("%s: не JSON, игнорирую", name)
        return {}
    return value if isinstance(value, dict) else {}


@dataclass
class Config:
    # Прокси и модели. Адрес и ключ подставляет платформа.
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    emb_model: str = "baai/bge-m3"
    reranker_model: str = "qwen/qwen3-reranker-8b"
    rerank_path: str = "/rerank"
    # Данные и кэш
    data_dir: str = "data"
    cache_dir: str = str(HERE / "cache")
    # Поиск и генерация
    top_k: int = 30
    reranker_top_n: int = 6
    max_tokens: int = 2048
    temperature: float = 0.1
    max_workers: int = 4
    max_history: int = 0          # 0 = вся история; для веба 12
    t_low: float | None = None    # порог реранкера для ABSTAIN; None = выключен
    bm25_backend: str = "auto"    # auto | own | bm25s (см. IMPLEMENTATION_NOTES.md)
    llm_extra_body: dict = field(default_factory=dict)
    # Флаги для A/B
    use_dense: bool = True
    use_ngram: bool = True
    use_rerank: bool = True
    use_ctx_query: bool = True
    use_guard: bool = True
    # Время и прочее
    deadline_sec: float = 1000.0
    debug: bool = False
    blocklist: tuple = ()         # дополнительные слова (env BLOCKLIST), удаляют предложение
    blocklist_path: str = str(HERE / "blocklist.txt")

    @classmethod
    def from_env(cls) -> "Config":
        blocklist = tuple(
            w.strip() for w in os.environ.get("BLOCKLIST", "").split(",") if w.strip()
        )
        return cls(
            llm_base_url=_text("LLM_BASE_URL", "OPENAI_BASE_URL"),
            llm_api_key=_text("LLM_API_KEY", "OPENAI_API_KEY"),
            llm_model=_text("LLM_MODEL", "GEN_MODEL", "OPENAI_MODEL"),
            emb_model=_text("EMB_MODEL", default="baai/bge-m3"),
            reranker_model=_text("RERANKER_MODEL", default="qwen/qwen3-reranker-8b"),
            rerank_path=_text("RERANK_PATH", default="/rerank"),
            data_dir=_text("DATA_DIR", default="data"),
            cache_dir=_text("CACHE_DIR", default=str(HERE / "cache")),
            top_k=_int("TOP_K", 30),
            reranker_top_n=_int("RERANKER_TOP_N", 6),
            max_tokens=_int("MAX_TOKENS", 2048),
            temperature=_float("TEMPERATURE", 0.1) or 0.0,
            max_workers=_int("MAX_WORKERS", 4),
            max_history=_int("MAX_HISTORY", 0),
            t_low=_float("T_LOW", None),
            bm25_backend=_text("BM25_BACKEND", default="auto"),
            llm_extra_body=_json_dict("LLM_EXTRA_BODY"),
            use_dense=_flag("USE_DENSE", True),
            use_ngram=_flag("USE_NGRAM", True),
            use_rerank=_flag("USE_RERANK", True),
            use_ctx_query=_flag("USE_CTX_QUERY", True),
            use_guard=_flag("USE_GUARD", True),
            deadline_sec=_float("DEADLINE_SEC", 1000.0) or 1000.0,
            debug=_flag("DEBUG", False),
            blocklist=blocklist,
            blocklist_path=_text("BLOCKLIST_PATH", default=str(HERE / "blocklist.txt")),
        )
