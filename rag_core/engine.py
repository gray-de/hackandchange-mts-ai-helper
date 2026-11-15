"""Engine: единая точка входа ядра (спецификация, раздел 9).

    engine = Engine(cfg, llm)
    engine.load("knowledge-base.zip")
    reply = engine.reply(dialog.parse(question))

Путь одного ответа:
  разбор диалога -> Q_last/Q_ctx -> поиск -> режим (gate) -> сборка контекста
  -> ОДИН вызов LLM -> guard -> Reply
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import dialog, gate, guard, kb_loader, prompts
from chunker import Chunk, build_chunks
from config import Config
from index import Index, build_index
from llm import LLMError
from retrieval import retrieve

log = logging.getLogger(__name__)


@dataclass
class Source:
    chunk_id: str
    doc: str
    path: list[str]
    line_start: int
    line_end: int
    score: float | None
    used: bool
    text: str = ""     # сам фрагмент: в отладке видно, что именно нашлось


@dataclass
class Reply:
    text: str
    mode: str
    products: list[str]
    sources: list[Source]
    timings_ms: dict
    tokens: dict
    suggest_lead: bool = False
    debug: dict | None = None


class Engine:
    def __init__(self, cfg: Config, llm=None):
        self.cfg = cfg
        self.llm = llm
        self.chunks: list[Chunk] = []
        self.index: Index | None = None
        self.rules: dict[str, list[str]] = {}

    # ---------- загрузка ----------
    def load(self, kb_zip_path: str) -> None:
        """Читает базу, режет на чанки и строит индекс. Вызывается один раз."""
        files = kb_loader.load_kb(kb_zip_path)
        all_chunks = build_chunks(files)
        # Правила хранятся отдельно по продуктам и в поиск не попадают (раздел 4).
        for chunk in all_chunks:
            if chunk.kind == "rules":
                self.rules.setdefault(chunk.product, []).append(chunk.text)
        self.chunks = [c for c in all_chunks if c.kind != "rules"]
        embedder = self.llm if self.cfg.use_dense else None
        self.index = build_index(self.chunks, embedder, self.cfg)
        log.info("Готово: %d чанков, правила по продуктам: %s, режим %s",
                 len(self.chunks), sorted(self.rules), self.index.mode)

    # ---------- ответ ----------
    def reply(self, messages: list[dialog.Message], debug: bool = False) -> Reply:
        if self.index is None:
            raise RuntimeError("Engine.load() не вызван")
        started = time.perf_counter()
        timings: dict[str, float] = {}
        history = dialog.limit_history(messages, self.cfg.max_history)
        last = dialog.last_user(history)
        if not last.strip():
            return self._reply(guard.FALLBACK_TEXT, "ABSTAIN", [], [], timings, {}, history, debug, {})

        # Q_ctx собирается из реплик клиента и последнего вопроса ассистента.
        # Части нужны отладке, чтобы было видно, из чего запрос сложился.
        if self.cfg.use_ctx_query:
            q_user, q_ask = dialog.ctx_parts(history)
            q_ctx = dialog.ctx_query(history) or last
        else:
            q_user, q_ask = last, ""
            q_ctx = last

        t0 = time.perf_counter()
        found = retrieve(self.index, self.llm, self.cfg, last, q_ctx)
        timings["retrieval"] = _ms(t0)
        fragments = [self.chunks[i] for i, _ in found.ranked]
        user_text = dialog.user_text(history)

        decision = gate.decide(
            last_user=last,
            user_text=user_text,
            products=found.products,
            has_domain_fragments=any(c.product in ("energy", "reference") for c in fragments),
            fragments_count=len(fragments),
            max_rerank=found.max_rerank,
            t_low=self.cfg.t_low,
        )
        rules_text, fragments_text, used_ids = prompts.assemble_context(
            [txt for p in found.products[:2] for txt in self.rules.get(p, [])],
            fragments,
        )
        user_message = prompts.build_user_message(
            decision.mode, rules_text, fragments_text,
            prompts.format_dialog(history), decision.missing_slots,
        )
        messages_for_llm = [
            {"role": "system", "content": prompts.SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ]

        t0 = time.perf_counter()
        try:
            raw, usage = self.llm.chat(messages_for_llm, self.cfg.max_tokens, self.cfg.temperature)
        except LLMError:
            log.exception("Ошибка генерации, запасной ответ")
            timings["generation"] = _ms(t0)
            return self._reply(guard.FALLBACK_TEXT, "ERROR", found.products, [],
                               timings, {}, history, debug, {})
        timings["generation"] = _ms(t0)

        sources_values = guard.source_values(rules_text + "\n" + fragments_text + "\n" + user_text)

        def fix(answer: str, bad: list[float]) -> str:
            text, _ = self.llm.chat(
                [{"role": "user", "content": prompts.fix_numbers_prompt(answer, [str(b) for b in bad])}],
                self.cfg.max_tokens, self.cfg.temperature,
            )
            return text

        text, flags = guard.check(raw, sources_values, self.cfg, fix)
        timings["total"] = _ms(started)

        sources = [
            Source(
                chunk_id=c.id, doc=c.doc, path=c.path, line_start=c.line_start,
                line_end=c.line_end, score=score, used=c.id in used_ids, text=c.text,
            )
            for c, (_, score) in zip(fragments, found.ranked)
        ]
        debug_info = {
            "q_last": last,
            "q_ctx": q_ctx,
            "q_user": q_user,
            "q_ask": q_ask,
            "reason": decision.reason,
            "missing_slots": decision.missing_slots,
            "guard": flags,
            "dense_used": found.dense_used,
            "index_mode": self.index.mode,
        }
        return self._reply(text, decision.mode, found.products, sources, timings,
                           usage, history, debug, debug_info)

    def reply_text(self, question: str) -> str:
        """Для пакетного режима: строка диалога -> текст ответа."""
        return self.reply(dialog.parse(question)).text

    def _reply(self, text, mode, products, sources, timings, tokens, history, debug, debug_info) -> Reply:
        last = dialog.last_user(history)
        lead = gate.suggest_lead(history, mode, products, last)
        info = None
        if debug:
            info = dict(debug_info)
            info["sources"] = [
                f"{s.doc} › {' › '.join(s.path) or '-'}: {s.score} {'[использован]' if s.used else ''}"
                for s in sources
            ]
            info["products"] = products
            info["timings_ms"] = timings
        return Reply(
            text=text, mode=mode, products=products, sources=sources,
            timings_ms=timings, tokens=tokens, suggest_lead=lead, debug=info,
        )


def _ms(since: float) -> float:
    return round((time.perf_counter() - since) * 1000, 1)
