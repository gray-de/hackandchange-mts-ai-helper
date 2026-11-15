"""Клиент к OpenAI-совместимому прокси: чат, эмбеддинги, реранк.

Надёжность (спецификация, раздел 11):
  - таймауты: connect 5 с, read 45 с; реранк - 3 с, без повторов;
  - 429, 5xx и сетевые ошибки: до 2 повторов с паузой 0.5 и 1.5 с, Retry-After учитывается;
  - если сервер отверг LLM_EXTRA_BODY (ошибка 400), повтор без него;
  - <think>...</think> удаляется, в ответ идёт только content;
  - finish_reason=length или пустой ответ: повтор с удвоенным max_tokens (не выше 8192).
Ключи и тексты запросов в лог не пишем.
"""
from __future__ import annotations

import logging
import re
import time

import numpy as np

from config import Config

log = logging.getLogger(__name__)
THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
RETRY_STATUS = {429, 500, 502, 503, 504}
RETRY_PAUSES = (0.5, 1.5)
MAX_TOKENS_CAP = 8192
EMB_BATCH = 64


class LLMError(RuntimeError):
    """Запрос не выполнен даже после повторов."""


class _BadRequest(LLMError):
    """Сервер отверг запрос (400). Используется, чтобы повторить без LLM_EXTRA_BODY."""


def clean_content(content: str) -> str:
    """Убирает размышления модели. Незакрытый <think> означает пустой ответ."""
    text = THINK_RE.sub("", content or "")
    if "<think>" in text.lower():
        text = re.split(r"<think>", text, flags=re.I)[0]
    return text.strip()


class LLMClient:
    def __init__(self, cfg: Config):
        # импорт здесь, чтобы остальные модули работали без httpx (офлайн-тесты)
        import httpx

        self._httpx = httpx
        self.cfg = cfg
        self._http = httpx.Client(
            base_url=cfg.llm_base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {cfg.llm_api_key}"},
            timeout=httpx.Timeout(45.0, connect=5.0),
        )

    # ---------- низкоуровневый POST с повторами ----------
    def _post(self, path: str, payload: dict, timeout=None, retries: int = 2) -> dict:
        last_error: Exception | None = None
        for attempt in range(retries + 1):
            pause = RETRY_PAUSES[min(attempt, len(RETRY_PAUSES) - 1)]
            try:
                response = self._http.post(path, json=payload, timeout=timeout)
            except self._httpx.HTTPError as exc:
                last_error = exc
            else:
                if response.status_code < 400:
                    return response.json()
                if response.status_code == 400:
                    raise _BadRequest(f"HTTP 400 от {path}")
                if response.status_code not in RETRY_STATUS:
                    raise LLMError(f"HTTP {response.status_code} от {path}")
                last_error = LLMError(f"HTTP {response.status_code} от {path}")
                retry_after = response.headers.get("Retry-After", "")
                if retry_after.replace(".", "", 1).isdigit():
                    pause = min(float(retry_after), 10.0)
            if attempt < retries:
                time.sleep(pause)
        raise LLMError(f"запрос не выполнен после повторов: {last_error}")

    # ---------- чат ----------
    def chat(self, messages: list[dict], max_tokens: int, temperature: float) -> tuple[str, dict]:
        """Возвращает (текст ответа, usage). Повторы по длине и пустому ответу."""
        usage_total = {"prompt": 0, "completion": 0}
        tokens = max_tokens
        use_extra = bool(self.cfg.llm_extra_body)
        text = ""
        for _ in range(3):
            text, finish, usage = self._chat_once(
                messages, tokens, temperature, use_extra)
            log.info(
                f"LLM ответ: finish={finish}, usage={usage}, tokens={tokens}, text_len={len(text)}")
            usage_total["prompt"] += int(usage.get("prompt_tokens", 0) or 0)
            usage_total["completion"] += int(
                usage.get("completion_tokens", 0) or 0)
            if finish == "length" or not text:
                if tokens >= MAX_TOKENS_CAP:
                    break
                tokens = min(tokens * 2, MAX_TOKENS_CAP)
                continue
            break
        return text, usage_total

    def _chat_once(self, messages, max_tokens, temperature, use_extra):
        payload = {
            "model": self.cfg.llm_model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if use_extra:
            payload.update(self.cfg.llm_extra_body)
        try:
            data = self._post("/chat/completions", payload)
        except _BadRequest:
            if not use_extra:
                raise
            log.warning("Сервер не принял LLM_EXTRA_BODY, повтор без него")
            self.cfg.llm_extra_body = {}
            return self._chat_once(messages, max_tokens, temperature, False)
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        return clean_content(message.get("content") or ""), choice.get("finish_reason"), data.get("usage") or {}

    # ---------- эмбеддинги ----------
    def embed(self, texts: list[str]) -> np.ndarray:
        """Эмбеддинги bge-m3, батчами по 64, нормализованные строки."""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMB_BATCH):
            batch = texts[start:start + EMB_BATCH]
            data = self._post(
                "/embeddings", {"model": self.cfg.emb_model, "input": batch})
            items = sorted(data.get("data") or [],
                           key=lambda item: item.get("index", 0))
            if len(items) != len(batch):
                raise LLMError(
                    "число эмбеддингов не совпадает с числом текстов")
            vectors.extend(item["embedding"] for item in items)
        arr = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms

    # ---------- реранк ----------
    def rerank(self, query: str, docs: list[str], top_n: int) -> list[tuple[int, float]]:
        """Возвращает пары (индекс документа, балл), по убыванию балла.
        Таймаут 3 с, без повторов: при сбое вызывающий код оставит порядок RRF."""
        payload = {
            "model": self.cfg.reranker_model,
            "query": query,
            "documents": docs,
            "top_n": top_n,
        }
        data = self._post(
            self.cfg.rerank_path,
            payload,
            timeout=self._httpx.Timeout(3.0),
            retries=0,
        )
        results = data.get("results") or data.get("data") or []
        pairs = [
            (int(item["index"]), float(
                item.get("relevance_score", item.get("score", 0.0))))
            for item in results
        ]
        return sorted(pairs, key=lambda pair: -pair[1])
