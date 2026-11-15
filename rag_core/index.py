"""Индекс: BM25, n-граммы (char_wb 3-5) и dense-матрица эмбеддингов.

Индекс строится при запуске процесса из knowledge-base.zip. Эмбеддинги
кэшируются в index_cache.npz по хэшу текста чанка и имени модели,
поэтому пересчитываются только изменившиеся чанки.
"""
from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import tempfile
from collections import Counter
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

import glossary
from chunker import Chunk

log = logging.getLogger(__name__)
K1 = 1.5
B = 0.75
EMB_BATCH = 64
CACHE_NAME = "index_cache.npz"


def bm25_tokens(text: str) -> list[str]:
    """Токены для BM25. Русские слова обрезаем до 6 букв: это грубый стеммер,
    он объединяет формы «счётчик / счетчики / счетчиков»."""
    return [t[:6] if len(t) > 6 else t for t in re.findall(r"\w+", glossary.norm(text))]


class OwnBM25:
    """Собственная реализация BM25 на numpy. Используется по умолчанию,
    потому что её можно проверить без внешних библиотек."""

    def __init__(self, tokenized: list[list[str]]):
        self.n = len(tokenized)
        self.doc_len = np.array([len(t) for t in tokenized], dtype=np.float32)
        self.avgdl = float(self.doc_len.mean()) if self.n else 1.0
        postings: dict[str, tuple[list[int], list[int]]] = {}
        for i, tokens in enumerate(tokenized):
            for term, tf in Counter(tokens).items():
                docs, tfs = postings.setdefault(term, ([], []))
                docs.append(i)
                tfs.append(tf)
        self.postings = {
            term: (np.array(d, dtype=np.int64), np.array(f, dtype=np.float32))
            for term, (d, f) in postings.items()
        }

    def get_scores(self, query_tokens: list[str]) -> np.ndarray:
        scores = np.zeros(self.n, dtype=np.float32)
        for term in set(query_tokens):
            posting = self.postings.get(term)
            if posting is None:
                continue
            docs, tfs = posting
            df = len(docs)
            idf = math.log(1 + (self.n - df + 0.5) / (df + 0.5))
            denom = tfs + K1 * (1 - B + B * self.doc_len[docs] / max(self.avgdl, 1e-6))
            scores[docs] += idf * tfs * (K1 + 1) / denom
        return scores


class Bm25sBackend:
    """Обёртка над библиотекой bm25s (включается BM25_BACKEND=bm25s).
    В песочнице разработки библиотека недоступна, поэтому путь не проверен."""

    def __init__(self, tokenized: list[list[str]]):
        import bm25s  # noqa: WPS433 - импорт внутри, чтобы модуль грузился без неё
        self._retriever = bm25s.BM25()
        self._retriever.index(tokenized)

    def get_scores(self, query_tokens: list[str]) -> np.ndarray:
        return np.asarray(self._retriever.get_scores(query_tokens), dtype=np.float32)


def _agrees(candidate, reference, tokenized: list[list[str]]) -> bool:
    """Проверка: на пробных запросах первые 5 результатов совпадают хотя бы на 3 позиции."""
    step = max(1, len(tokenized) // 5)
    probes = [t[:8] for t in tokenized[::step] if t][:5]
    for query in probes:
        a = candidate.get_scores(query)
        b = reference.get_scores(query)
        if a.shape != b.shape or not np.all(np.isfinite(a)):
            return False
        if len(set(np.argsort(-a)[:5]) & set(np.argsort(-b)[:5])) < 3:
            return False
    return True


def make_bm25(tokenized: list[list[str]], backend: str):
    """backend: auto (bm25s, если работает и согласуется с собственной), bm25s, own."""
    reference = OwnBM25(tokenized)
    if backend not in ("auto", "bm25s"):
        return reference
    try:
        candidate = Bm25sBackend(tokenized)
        if _agrees(candidate, reference, tokenized):
            log.info("BM25: используется bm25s")
            return candidate
        log.warning("bm25s расходится с собственной реализацией, использую собственную")
    except Exception:
        log.warning("bm25s недоступна, использую собственную реализацию BM25")
    return reference


def top_indices(scores: np.ndarray, k: int) -> list[int]:
    """Индексы k лучших значений с положительным баллом, по убыванию."""
    n = len(scores)
    if n == 0 or k <= 0:
        return []
    k = min(k, n)
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx], kind="stable")]
    return [int(i) for i in idx if scores[i] > 0]


@dataclass
class Index:
    chunks: list[Chunk]
    bm25: object
    ngram_vec: TfidfVectorizer
    ngram_mat: object
    dense: np.ndarray | None   # строки нормализованы, float32

    @property
    def mode(self) -> str:
        return "FULL" if self.dense is not None else "LEXICAL"

    def bm25_scores(self, text: str) -> np.ndarray:
        return self.bm25.get_scores(bm25_tokens(text))

    def ngram_scores(self, text: str) -> np.ndarray:
        query = self.ngram_vec.transform([glossary.norm(text)])
        return (self.ngram_mat @ query.T).toarray().ravel()


def _cache_key(text: str, model: str) -> str:
    return hashlib.sha1(f"{text}|{model}".encode("utf-8")).hexdigest()


def _dense_matrix(chunks: list[Chunk], embedder, cfg) -> np.ndarray:
    keys = [_cache_key(c.search_text, cfg.emb_model) for c in chunks]
    cache_path = os.path.join(cfg.cache_dir, CACHE_NAME)
    cached: dict[str, np.ndarray] = {}
    try:
        if os.path.exists(cache_path):
            with np.load(cache_path, allow_pickle=False) as z:
                cached = dict(zip(z["keys"].tolist(), z["vecs"]))
    except Exception:
        log.warning("Кэш индекса не прочитан, пересчитываю эмбеддинги")
        cached = {}

    missing = [i for i, k in enumerate(keys) if k not in cached]
    if missing:
        vectors = embedder.embed([chunks[i].search_text for i in missing])
        for i, vec in zip(missing, vectors):
            cached[keys[i]] = vec
        _save_cache(cache_path, {k: cached[k] for k in keys})
    log.info("Эмбеддинги: %d из %d взяты из кэша", len(keys) - len(missing), len(keys))
    return np.vstack([cached[k] for k in keys]).astype(np.float32)


def _save_cache(path: str, data: dict[str, np.ndarray]) -> None:
    """Пишет кэш атомарно. Если папка не доступна для записи, это не ошибка."""
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".npz")
        os.close(fd)
        np.savez(tmp, keys=np.array(list(data.keys())), vecs=np.stack(list(data.values())))
        os.replace(tmp if tmp.endswith(".npz") else tmp + ".npz", path)
    except Exception:
        log.warning("Кэш индекса не записан (папка недоступна), это не критично")


def build_index(chunks: list[Chunk], embedder, cfg) -> Index:
    """Строит все три канала поиска. Если эмбеддинги недоступны - режим LEXICAL."""
    texts = [c.search_text for c in chunks]
    bm25 = make_bm25([bm25_tokens(t) for t in texts], cfg.bm25_backend)
    ngram_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    ngram_mat = ngram_vec.fit_transform([glossary.norm(t) for t in texts])

    dense = None
    if cfg.use_dense and embedder is not None:
        try:
            dense = _dense_matrix(chunks, embedder, cfg)
        except Exception:
            log.exception("Эмбеддинги недоступны: режим LEXICAL (BM25 + n-граммы)")
    index = Index(chunks=chunks, bm25=bm25, ngram_vec=ngram_vec, ngram_mat=ngram_mat, dense=dense)
    log.info("Индекс построен: %d чанков, режим %s", len(chunks), index.mode)
    return index
