"""Поиск: три канала по двум запросам, RRF, маршрутизация продукта, реранк.

Порядок шагов (спецификация, раздел 6, S2-S7):
  Q_last, Q_ctx -> каналы (dense / BM25 / n-граммы) -> RRF -> топ-20
  -> маршрутизация продукта -> бонус основным продуктам -> топ-15
  -> реранк по Q_ctx -> 6 лучших
"""
from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass

import glossary
from chunker import Chunk
from index import Index, top_indices

log = logging.getLogger(__name__)
RRF_K = 60
CHANNEL_WEIGHT = {"dense": 1.0, "bm25": 1.0, "ngram": 0.6}
QUERY_WEIGHT = {"last": 1.0, "ctx": 0.8}
FUSED_TOP = 20
RERANK_INPUT = 15
MAIN_BOOST = 1.15
SECOND_PRODUCT_RATIO = 0.6
TRIGGER_BONUS = 0.5
ROUTABLE = ("solar", "askue", "losses", "meter_reading", "orem", "general")
RERANK_DOC_LIMIT = 2000


@dataclass
class Retrieval:
    q_last: str
    q_ctx: str
    products: list[str]                  # 0-2 основных продукта
    ranked: list[tuple[int, float | None]]  # (индекс чанка, балл реранкера) - лучшие 6
    max_rerank: float | None
    dense_used: bool


def rrf_fuse(lists: list[tuple[float, list[int]]]) -> dict[int, float]:
    """Reciprocal Rank Fusion: сумма weight / (60 + ранг) по всем спискам."""
    scores: dict[int, float] = defaultdict(float)
    for weight, ranked in lists:
        for rank, idx in enumerate(ranked, start=1):
            scores[idx] += weight / (RRF_K + rank)
    return scores


def route(top: list[tuple[int, float]], chunks: list[Chunk], trigger_text: str) -> list[str]:
    """Выбирает основной продукт и, если нужно, второй."""
    score: dict[str, float] = defaultdict(float)
    for idx, value in top:
        product = chunks[idx].product
        if product in ROUTABLE:
            score[product] += value
    for product, hits in glossary.trigger_hits(trigger_text).items():
        if product in ROUTABLE:
            score[product] += TRIGGER_BONUS * hits
    ranked = sorted(((s, p) for p, s in score.items() if s > 0), reverse=True)
    if not ranked:
        return []
    main_score, main = ranked[0]
    products = [main]
    if len(ranked) > 1 and ranked[1][0] >= SECOND_PRODUCT_RATIO * main_score:
        products.append(ranked[1][1])
    return products


def retrieve(index: Index, llm, cfg, q_last: str, q_ctx: str) -> Retrieval:
    queries = [("last", q_last)]
    if q_ctx and q_ctx != q_last:
        queries.append(("ctx", q_ctx))

    # S4: эмбеддинги обоих запросов одним батчем. Если не вышло - без dense-канала.
    qvecs: dict[str, object] = {}
    if index.dense is not None and llm is not None:
        try:
            vectors = llm.embed([text for _, text in queries])
            qvecs = {name: vectors[i] for i, (name, _) in enumerate(queries)}
        except Exception:
            log.warning("Эмбеддинг запроса не получен, dense-канал пропущен")

    lists: list[tuple[float, list[int]]] = []
    for name, text in queries:
        wq = QUERY_WEIGHT[name]
        if name in qvecs:
            lists.append((wq * CHANNEL_WEIGHT["dense"],
                          top_indices(index.dense @ qvecs[name], cfg.top_k)))
        expanded = glossary.expand(text)   # S3: синонимы только для лексических каналов
        lists.append((wq * CHANNEL_WEIGHT["bm25"],
                      top_indices(index.bm25_scores(expanded), cfg.top_k)))
        if cfg.use_ngram:
            lists.append((wq * CHANNEL_WEIGHT["ngram"],
                          top_indices(index.ngram_scores(expanded), cfg.top_k)))

    fused = rrf_fuse(lists)
    top = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:FUSED_TOP]

    trigger_text = q_ctx or q_last
    products = route(top, index.chunks, trigger_text)
    boosted = [
        (idx, value * (MAIN_BOOST if index.chunks[idx].product in products else 1.0))
        for idx, value in top
    ]
    boosted.sort(key=lambda kv: (-kv[1], kv[0]))

    candidates = [idx for idx, _ in boosted[:RERANK_INPUT]]
    ranked: list[tuple[int, float | None]] = [(idx, None) for idx in candidates]
    if cfg.use_rerank and llm is not None and candidates:
        docs = [index.chunks[i].search_text[:RERANK_DOC_LIMIT] for i in candidates]
        try:
            pairs = llm.rerank(q_ctx or q_last, docs, top_n=len(docs))   # S7
            ranked = [(candidates[i], score) for i, score in pairs if 0 <= i < len(candidates)]
        except Exception:
            log.warning("Реранк недоступен: порядок RRF")

    ranked = ranked[: cfg.reranker_top_n]
    max_rerank = ranked[0][1] if ranked and ranked[0][1] is not None else None
    return Retrieval(
        q_last=q_last,
        q_ctx=q_ctx,
        products=products,
        ranked=ranked,
        max_rerank=max_rerank,
        dense_used=bool(qvecs),
    )
