"""Проверка качества ядра на наборе вопросов с эталонными ответами.

Пары «вопрос — эталон» лежат отдельными файлами в eval/cases/, по одному на пару.
Формат простой:

    # Вопрос
    Сколько стоит станция на 15 кВт?

    # Эталон
    Ориентир — от 900 тысяч рублей по данным базы.

Строки, начинающиеся с решётки, — служебные заголовки. Всё остальное считается
текстом. Появился новый вопрос — положите рядом 19.txt, он попадёт в прогон.

Запуск без интерфейса: прогоняет вопросы через настоящее ядро, снимает след
(поисковый запрос, найденные куски и их баллы) и оценивает результат.

Судья видит весь путь ответа сразу: вопрос, поисковый запрос, найденные куски и сам
ответ. Поэтому он ставит не только балл, но и говорит, что чинить: поиск, подсказку
модели, правила выбора режима или саму базу знаний.

Проверки, которые считает скрипт, а не модель: длина ответа, служебные слова на экране,
режим ответа. Их не надо ни у кого спрашивать — они считаются точно и бесплатно.

    python eval/evaluate.py                  # все пары из cases/
    python eval/evaluate.py --repeat 3       # три прогона, видно разброс
    python eval/evaluate.py --only 16,17     # только выбранные
    python eval/evaluate.py --no-judge       # без оценок, только след поиска

Что получается на выходе, в папку eval/out/ (в Git не попадает):

    report.md        читаемый отчёт: сводка, таблица, разбор по вопросам
    report.json      те же данные машинно, для сравнения прогонов
    answers.csv      id,answer — наши ответы в формате сдачи

Оценка относительная: эталонный ответ принят за 0.5. Ответ хуже эталона
получает меньше, ответ лучше — больше, вплоть до 1.0. Так видно не «похоже
на эталон», а «насколько мы полезнее».
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import io
import json
import logging
import os
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "rag_core"))


def _load_dotenv() -> None:
    """Подхватывает .env из корня проекта: ключ ядра и настройки поиска."""
    path = ROOT / ".env"
    if not path.is_file():
        return
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(path, override=False)


_load_dotenv()

# ======================================================================
#  МЕСТО ДЛЯ КЛЮЧА И МОДЕЛИ СУДЬИ
#  Вставьте значения ниже или задайте переменные окружения.
# ======================================================================
JUDGE_BASE_URL = os.environ.get("EVAL_LLM_BASE_URL", "")
JUDGE_API_KEY = os.environ.get("EVAL_LLM_API_KEY", "")
JUDGE_MODEL = os.environ.get("EVAL_LLM_MODEL", "")

CASES_DIR = HERE / "cases"
KB_ZIP = ROOT / "kb" / "knowledge-base.zip"
OUT_DIR = HERE / "out"

log = logging.getLogger("evaluate")

# ---------------------------------------------------------------- шкала

SCORE_ANCHORS = """\
Шкала от 0 до 1, эталонный ответ принят за 0.5:
  0.0       ответ пустой, не по теме или прямо противоречит базе
  0.1-0.3   хуже эталона: часть нужных фактов потеряна или искажена
  0.4-0.6   на уровне эталона: те же факты, та же польза для клиента
  0.7-0.9   лучше эталона: полнее, точнее, полезнее
  1.0       идеальный ответ: всё существенное из эталона плюс то, чего в нём не хватает
"""

JUDGE_PROMPT = """Ты оцениваешь ответ ИИ-консультанта по энергетическим продуктам и разбираешь,
где именно ответ чинить.

У тебя весь путь ответа: вопрос клиента, поисковый запрос, куски базы знаний,
которые система нашла, и сам ответ.

{anchors}

Как оценивать:
Сравнивай смысл, а не формулировки. Эталон — один из вариантов хорошего ответа,
а не единственно верный: если система ответила иначе, но точнее и полнее — это выше 0.5.
Проверь, не выдуманы ли факты: числа, сроки, названия оборудования.

Как определить, что чинить. Выбери одно:
  поиск  — в найденных кусках нет нужных сведений, поэтому ответ неполон;
  ответ  — нужные сведения в кусках есть, но модель их не использовала;
  режим  — выбран неподходящий режим: задан уточняющий вопрос вместо ответа, или
           наоборот, или зря предложен специалист;
  данные — нужного факта нет в базе знаний вообще, эталон его упоминает;
  нет    — ответ в порядке.

Вопрос клиента:
{question}

Поисковый запрос, с которым система искала:
{query}

Найденные куски базы знаний:
{chunks}

Режим, который выбрала система: {mode} — {mode_means}

Эталонный ответ:
{reference}

Ответ проверяемой системы:
{candidate}

Верни строго JSON без пояснений вокруг:
{{"score": 0.0,
  "verdict": "хуже|на уровне|лучше",
  "why": "одно предложение",
  "missing": ["чего не хватает из эталона"],
  "extra": ["что система добавила полезного"],
  "errors": ["выдуманные или неверные утверждения"],
  "relevant_chunks": [номера кусков, где есть нужное для ответа],
  "blame": "поиск|ответ|режим|данные|нет",
  "fix": ["что конкретно поменять, по одной фразе на пункт"]}}"""

BLAME_LABEL = {
    "поиск": "Поиск",
    "ответ": "Модель",
    "режим": "Режим ответа",
    "данные": "База знаний",
    "нет": "В порядке",
}

# Что означает режим — судье нужно это знать, чтобы судить о его уместности.
MODE_MEANS = {
    "ANSWER": "система решила, что отвечает по делу",
    "CLARIFY": "система решила, что данных мало, и задаёт уточняющий вопрос",
    "HANDOFF": "система решила, что вопрос не её и передаёт специалисту",
    "ABSTAIN": "система решила, что в базе знаний ответа нет",
    "ERROR": "система не смогла получить ответ у модели",
}


# ---------------------------------------------------------------- данные

# Файл пары: заголовок раздела и текст под ним до следующего заголовка.
SECTION_RE = re.compile(
    r"^#\s*(вопрос|эталон|комментарий|проверяет|ожидаемый режим)\s*$", re.I | re.M
)

# Блок — группа пар с общим ожидаемым поведением. Имя блока пишется в файле
# строкой «# Проверяет», значение — одним из этих слов.
BLOCKS = {
    "ответ": "Ответ по делу: должны получить содержательный ответ",
    "уточнение": "Уточнение: данных мало, нужно спросить, а не выдумывать",
    "отказ": "Отказ: в базе нет ответа, честно сказать об этом",
    "специалист": "Передача специалисту: вопрос не наш",
    "заявка": "Заявка: предложить оставить контакт, не навязывая",
}

# Какой режим ядра соответствует ожиданию.
EXPECTED_MODE = {
    "ответ": "ANSWER",
    "уточнение": "CLARIFY",
    "отказ": "ABSTAIN",
    "специалист": "HANDOFF",
    "заявка": "ANSWER",
}


def parse_case(text: str) -> dict[str, str]:
    """Разбирает файл пары на части: вопрос, эталон, комментарий.

    Заголовки «# Вопрос» и «# Эталон» регистр не различают. Пустые строки
    сохраняются: в диалогах они разделяют реплики.
    """
    parts: dict[str, str] = {}
    marks = list(SECTION_RE.finditer(text))
    for index, match in enumerate(marks):
        start = match.end()
        end = marks[index + 1].start() if index + 1 < len(marks) else len(text)
        body = text[start:end].strip("\n")
        parts[match.group(1).lower()] = body.strip()
    return parts


def read_cases(directory: Path) -> list[dict[str, str]]:
    """Все пары из папки: id — имя файла без расширения."""
    if not directory.is_dir():
        return []
    cases: list[dict[str, str]] = []
    for path in sorted(directory.glob("*.txt"), key=_case_order):
        parts = parse_case(path.read_text(encoding="utf-8-sig"))
        question = parts.get("вопрос", "").strip()
        if not question:
            log.warning("Пропущен %s: нет строки «# Вопрос»", path.name)
            continue
        block = parts.get("проверяет", "").strip().lower()
        if block and block not in BLOCKS:
            log.warning("%s: неизвестный блок «%s», будет «ответ»", path.name, block)
            block = ""
        expected = parts.get("ожидаемый режим", "").strip().upper()
        if block and not expected:
            expected = EXPECTED_MODE.get(block, "")

        cases.append({
            "id": path.stem,
            "question": question,
            "reference": parts.get("эталон", "").strip(),
            "note": parts.get("комментарий", "").strip(),
            "block": block or "ответ",
            "expected_mode": expected,
            "file": path.name,
        })
    return cases


def _case_order(path: Path) -> tuple:
    """Числовые имена идут по возрастанию, остальные — после них по алфавиту."""
    stem = path.stem
    return (0, int(stem), "") if stem.isdigit() else (1, 0, stem.lower())


def has_dialog_markers(text: str) -> bool:
    return bool(re.search(r"^\s*(Пользователь|Ассистент)\s*:", text or "", re.M))


# ---------------------------------------------------------------- судья

def _extract_json(text: str) -> dict:
    """Достаёт JSON из ответа модели, даже если он в обёртке из текста."""
    raw = (text or "").strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.M).strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end <= start:
        return {}
    try:
        value = json.loads(raw[start:end + 1])
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


class Judge:
    """Оценщик: отдельная модель, отдельный счёт токенов."""

    def __init__(self, cfg) -> None:
        from llm import LLMClient

        self.ready = bool(JUDGE_BASE_URL and JUDGE_API_KEY and JUDGE_MODEL)
        self.calls = 0
        self.failed = 0
        self.last_raw = ""
        self.prompt_tokens = 0
        self.completion_tokens = 0
        if not self.ready:
            self._client = None
            return
        judge_cfg = dataclasses.replace(
            cfg,
            llm_base_url=JUDGE_BASE_URL,
            llm_api_key=JUDGE_API_KEY,
            llm_model=JUDGE_MODEL,
            max_tokens=1500,
        )
        self._client = LLMClient(judge_cfg)

    def _ask(self, prompt: str, attempts: int = 2) -> dict:
        """Спрашивает судью. Пустой или неразборчивый ответ — повод повторить.

        Судья отвечает медленно и иногда обрывается. Один повтор заметно
        повышает долю оценённых пар и ничего не стоит, когда всё и так хорошо.
        """
        if not self.ready:
            return {}
        for attempt in range(attempts):
            self.calls += 1
            try:
                text, usage = self._client.chat(
                    [{"role": "user", "content": prompt}], 1500, 0.0,
                )
            except Exception as exc:  # сбой судьи не должен ронять прогон
                log.warning("Судья не ответил (%d из %d): %s",
                            attempt + 1, attempts, type(exc).__name__)
                continue
            self.prompt_tokens += int(usage.get("prompt", 0) or 0)
            self.completion_tokens += int(usage.get("completion", 0) or 0)
            verdict = _extract_json(text)
            if verdict:
                return verdict
            log.warning("Судья ответил не по форме (%d из %d)", attempt + 1, attempts)
            self.last_raw = (text or "")[:400]
        self.failed += 1
        return {}

    def score(self, question: str, reference: str, candidate: str,
              query: str, chunks: list[dict], mode: str = "") -> dict:
        """Один разбор: балл, объяснение, что чинить и какие куски пригодились."""
        verdict = self._ask(JUDGE_PROMPT.format(
            anchors=SCORE_ANCHORS,
            question=question,
            query=query or "(запрос не сохранён)",
            chunks=_format_chunks(chunks),
            mode=mode or "не указан",
            mode_means=MODE_MEANS.get(mode, "система не сообщила"),
            reference=reference or "(эталона нет)",
            candidate=candidate,
        ))
        if not verdict:
            return {"score": None, "judged": False,
                    "why": "судья не ответил после повтора"}
        try:
            score = float(verdict.get("score"))
        except (TypeError, ValueError):
            return {"score": None, "judged": False,
                    "why": "судья вернул ответ без балла"}

        blame = str(verdict.get("blame") or "").strip().lower()
        # Номера кусков приходят как числа или как строки, приводим к числам.
        numbered = []
        for value in verdict.get("relevant_chunks") or []:
            try:
                numbered.append(int(value))
            except (TypeError, ValueError):
                continue

        return {
            "score": max(0.0, min(1.0, score)),
            "judged": True,
            "verdict": str(verdict.get("verdict") or ""),
            "why": str(verdict.get("why") or ""),
            "missing": [str(x) for x in (verdict.get("missing") or [])],
            "extra": [str(x) for x in (verdict.get("extra") or [])],
            "errors": [str(x) for x in (verdict.get("errors") or [])],
            "blame": blame if blame in BLAME_LABEL else "нет",
            "fix": [str(x) for x in (verdict.get("fix") or []) if str(x).strip()],
            "relevant_chunks": numbered,
        }


def _format_chunks(sources: list[dict]) -> str:
    """Куски в том виде, в каком их видит судья: номер, откуда, текст."""
    if not sources:
        return "(ничего не найдено)"
    blocks = []
    for index, source in enumerate(sources, start=1):
        text = " ".join((source.get("text") or "").split())
        used = " — вошёл в ответ" if source.get("used") else ""
        blocks.append(
            f"[{index}] {text[:1200]}\n"
            f"    источник: {source.get('path') or source.get('doc')}"
            f" ({source.get('doc')}, строки {source.get('lines')}){used}"
        )
    return "\n\n".join(blocks)


# ---------------------------------------------------------------- прогон

def parallel_map(func, items: list, workers: int) -> list:
    """Применяет функцию к каждому элементу одновременно, сохраняя порядок.

    Потоки, а не процессы: ядро почти всё время ждёт сеть, поэтому потоки
    дают ускорение, а память не копируется. Ошибка одного элемента не мешает
    остальным — на её месте окажется None.
    """
    if workers <= 1 or len(items) <= 1:
        return [func(item) for item in items]

    results: list = [None] * len(items)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(func, item): index for index, item in enumerate(items)}
        for future in as_completed(futures):
            index = futures[future]
            try:
                results[index] = future.result()
            except Exception as exc:
                log.warning("Элемент %d не обработан: %s", index, type(exc).__name__)
    return results


def answer_one(engine, case: tuple[str, str]) -> dict:
    """Один вопрос: ответ ядра и полный след поиска."""
    import dialog

    qid, question = case
    started = time.perf_counter()
    record: dict = {
        "id": qid,
        "question": question,
        "multi_turn": has_dialog_markers(question),
    }
    try:
        reply = engine.reply(dialog.parse(question), debug=True)
    except Exception as exc:
        log.warning("Вопрос %s: ошибка %s", qid, type(exc).__name__)
        record.update({
            "answer": "",
            "error": type(exc).__name__,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
        })
        return record

    info = reply.debug or {}
    # Куски берём из reply.sources: в debug.sources лежат уже готовые строки.
    sources = []
    for source in reply.sources or []:
        sources.append({
            "chunk_id": source.chunk_id,
            "doc": source.doc,
            "path": " › ".join(source.path or []),
            "lines": f"{source.line_start}-{source.line_end}",
            "score": source.score,
            "used": bool(source.used),
            "text": source.text or "",
        })

    record.update({
        "answer": reply.text,
        "mode": reply.mode,
        "products": list(reply.products or []),
        "reason": info.get("reason"),
        "q_last": info.get("q_last"),
        "q_ctx": info.get("q_ctx"),
        "missing_slots": list(info.get("missing_slots") or []),
        "suggest_lead": bool(reply.suggest_lead),
        "timings_ms": dict(reply.timings_ms or {}),
        "tokens": dict(reply.tokens or {}),
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
        "sources": sources,
    })
    log.info("Вопрос %s: %s, %d символов, %.1f с",
             qid, reply.mode, len(reply.text or ""), record["elapsed_ms"] / 1000)
    return record


def run_once(engine, questions: list[tuple[str, str]],
             references: dict[str, str] | None = None,
             workers: int = 1) -> dict[str, dict]:
    """Один прогон набора: ответ плюс полный след поиска по каждому вопросу."""
    references = references or {}

    raw = parallel_map(lambda case: answer_one(engine, case), questions, workers)
    results: dict[str, dict] = {}
    for case, record in zip(questions, raw):
        if record is not None:
            results[case[0]] = record

    # Проверки скриптом считаем после прогона: для них нужен эталон.
    for qid, record in results.items():
        record["checks"] = script_checks({**record, "reference": references.get(qid, "")})
    return results


def retrieval_metrics(record: dict) -> dict:
    """Точность поиска: сколько найденных кусков пригодились и на каком месте первый.

    Нужность определяет судья: он отмечает номера кусков, где есть сведения для
    ответа. Если оценок нет — метрика пустая, а не нулевая: пустое честнее.
    """
    sources = record.get("sources") or []
    verdict = record.get("judge") or {}
    numbered = verdict.get("relevant_chunks")
    if numbered is None:
        return {}

    flags = [(index + 1) in set(numbered) for index in range(len(sources))]
    if not sources:
        return {}
    first = next((index + 1 for index, ok in enumerate(flags) if ok), None)
    return {
        "chunks": len(flags),
        "relevant": sum(flags),
        "precision": round(sum(flags) / len(flags), 3),
        "first_hit": first,
        "hit_rate": 1 if first else 0,
        "mrr": round(1 / first, 3) if first else 0.0,
    }


# ---------------------------------------------------------------- проверки скриптом

MAX_WORDS = 150          # требование кейса, п. 117: не более 150 слов, кроме резюме
FORBIDDEN_WORDS = (
    "фрагмент", "фрагменты", "фрагментов",
    "чанк", "чанки", "база знаний", "базе знаний",
    "system prompt", "системный промпт",
)
WORD_RE = re.compile(r"[\w\-]+", re.U)


def answer_words(text: str) -> int:
    """Сколько слов в ответе. Числа и дефисные слова считаются за слово."""
    return len(WORD_RE.findall(text or ""))


def script_checks(record: dict) -> dict:
    """Проверки, которые считает скрипт: их не надо спрашивать у модели.

    Длина — требование кейса. Служебные слова — их не должно быть на экране
    у клиента. Длина эталона нужна для сравнения: если наш ответ длиннее
    в полтора раза, это повод посмотреть, не растекаемся ли мы мыслью.
    """
    answer = record.get("answer") or ""
    reference = record.get("reference") or ""
    words = answer_words(answer)

    lowered = answer.lower()
    found = [word for word in FORBIDDEN_WORDS if word in lowered]

    sentences = [s for s in re.split(r"(?<=[.!?])\s+", answer.strip()) if s]
    questions_in_answer = sum(1 for s in sentences if s.rstrip().endswith("?"))

    return {
        "words": words,
        "reference_words": answer_words(reference) if reference else None,
        "over_limit": words > MAX_WORDS,
        "forbidden": found,
        "questions": questions_in_answer,
        "empty": not answer.strip(),
    }


# ---------------------------------------------------------------- отчёт

def _fmt(value, digits: int = 2) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _median(values: list[float]):
    clean = [v for v in values if isinstance(v, (int, float))]
    return round(statistics.median(clean), 3) if clean else None


def build_report(runs: list[dict[str, dict]], questions: list[tuple[str, str]],
                 references: dict[str, str], judge: Judge, meta: dict,
                 notes: dict[str, str] | None = None) -> dict:
    """Собирает сводку и разбор по вопросам из всех прогонов."""
    order = [qid for qid, _ in questions]
    items = []
    for qid in order:
        attempts = [run[qid] for run in runs if qid in run]
        if not attempts:
            continue
        first = attempts[0]
        scores = [a.get("judge", {}).get("score") for a in attempts]
        clean = [s for s in scores if isinstance(s, (int, float))]
        item = {
            "id": qid,
            "question": first["question"],
            "multi_turn": first.get("multi_turn", False),
            "reference": references.get(qid, ""),
            "note": (notes or {}).get(qid, ""),
            "block": (notes or {}).get(f"{qid}:block", "ответ"),
            "expected_mode": (notes or {}).get(f"{qid}:mode", ""),
            "answer": first.get("answer", ""),
            "mode": first.get("mode"),
            "products": first.get("products", []),
            "reason": first.get("reason"),
            "q_last": first.get("q_last"),
            "q_ctx": first.get("q_ctx"),
            "missing_slots": first.get("missing_slots", []),
            "suggest_lead": first.get("suggest_lead", False),
            "elapsed_ms": first.get("elapsed_ms"),
            "timings_ms": first.get("timings_ms", {}),
            "error": first.get("error"),
            "score": round(statistics.mean(clean), 3) if clean else None,
            "score_min": min(clean) if clean else None,
            "score_max": max(clean) if clean else None,
            "score_spread": round(max(clean) - min(clean), 3) if len(clean) > 1 else None,
            "per_run": clean,
            "verdict": attempts[0].get("judge", {}).get("verdict"),
            "why": attempts[0].get("judge", {}).get("why"),
            "missing": attempts[0].get("judge", {}).get("missing", []),
            "extra": attempts[0].get("judge", {}).get("extra", []),
            "errors": attempts[0].get("judge", {}).get("errors", []),
            "blame": attempts[0].get("judge", {}).get("blame", ""),
            "blame_check": "",
            "fix": attempts[0].get("judge", {}).get("fix", []),
            "relevant_chunks": attempts[0].get("judge", {}).get("relevant_chunks", []),
            "sources": attempts[0].get("sources", []),
            "retrieval": first.get("retrieval", {}),
            "checks": first.get("checks", {}),
        }
        # Сверяем слово судьи с тем, что видно по данным: если он говорит «поиск»,
        # а нужный кусок был первым, — он, скорее всего, ошибся.
        item["blame_check"] = _verify_blame(item)
        items.append(item)

    scores = [i["score"] for i in items if isinstance(i["score"], (int, float))]
    spreads = [i["score_spread"] for i in items if isinstance(i["score_spread"], (int, float))]

    # В метриках бывают пустые значения: нужного куска не нашлось, судья не ответил.
    # Считаем только числа, иначе среднее падает на None.
    def numbers(key: str) -> list[float]:
        values = [i["retrieval"].get(key) for i in items if i["retrieval"]]
        return [v for v in values if isinstance(v, (int, float))]

    precisions = numbers("precision")
    mrrs = numbers("mrr")
    hits = numbers("hit_rate")
    firsts = numbers("first_hit")

    summary = {
        "questions": len(items),
        "runs": len(runs),
        "scored": len(scores),
        "mean_score": round(statistics.mean(scores), 3) if scores else None,
        "median_score": _median(scores),
        "at_or_above_reference": (
            round(sum(1 for s in scores if s >= 0.5) / len(scores), 3) if scores else None
        ),
        "better_than_reference": (
            round(sum(1 for s in scores if s > 0.55) / len(scores), 3) if scores else None
        ),
        "below_reference": (
            round(sum(1 for s in scores if s < 0.45) / len(scores), 3) if scores else None
        ),
        "mean_spread": round(statistics.mean(spreads), 3) if spreads else None,
        "retrieval_precision": round(statistics.mean(precisions), 3) if precisions else None,
        "retrieval_hit_rate": round(statistics.mean(hits), 3) if hits else None,
        "retrieval_mrr": round(statistics.mean(mrrs), 3) if mrrs else None,
        "retrieval_first_hit_avg": round(statistics.mean(firsts), 2) if firsts else None,
        "multi_turn": sum(1 for i in items if i["multi_turn"]),
        "errors": sum(1 for i in items if i.get("error")),
        "checks": _checks_summary(items),
        "blocks": _block_summary(items),
        "unscored": [i["id"] for i in items if i.get("score") is None],
        "judge_failed": judge.failed,
        "blame": _blame_counts(items),
        "blame_doubts": [
            {"id": i["id"], "reason": i["blame_check"]}
            for i in items if i.get("blame_check")
        ],
        "fixes": _collect_fixes(items),
        "judge_calls": judge.calls,
        "judge_tokens": {
            "prompt": judge.prompt_tokens,
            "completion": judge.completion_tokens,
        },
    }
    return {"meta": meta, "summary": summary, "items": items}


def _block_summary(items: list[dict]) -> list[dict]:
    """Сводка по блокам: сколько пар, средний балл, совпал ли режим.

    Блок нужен, чтобы править поведение, а не отдельные ответы. Если в блоке
    «отказ» средний балл низкий — чинить надо правило отказа, а не поиск.
    """
    order = list(BLOCKS)
    groups: dict[str, list[dict]] = {}
    for item in items:
        groups.setdefault(item.get("block") or "ответ", []).append(item)

    rows = []
    for name in order + [k for k in groups if k not in order]:
        group = groups.get(name)
        if not group:
            continue
        scores = [i["score"] for i in group if isinstance(i.get("score"), (int, float))]
        mode_total = mode_ok = 0
        wrong = []
        for item in group:
            expected = item.get("expected_mode")
            if not expected:
                continue
            mode_total += 1
            if item.get("mode") == expected:
                mode_ok += 1
            else:
                wrong.append(f"{item['id']} ({item.get('mode') or '—'})")
        rows.append({
            "block": name,
            "title": BLOCKS.get(name, name),
            "count": len(group),
            "mean_score": round(statistics.mean(scores), 3) if scores else None,
            "mode_total": mode_total,
            "mode_ok": mode_ok,
            "mode_rate": round(mode_ok / mode_total, 3) if mode_total else None,
            "wrong_modes": wrong,
            "ids": [i["id"] for i in group],
        })
    return rows


def _verify_blame(item: dict) -> str:
    """Проверяет слово судьи по цифрам: пустая строка — согласны, иначе причина.

    Судья видит данные, но ошибается регулярно. Здесь ловятся два явных
    противоречия, которые видно по цифрам без всякой модели.
    """
    blame = item.get("blame") or ""
    retrieval = item.get("retrieval") or {}
    if not retrieval:
        return ""

    hit = retrieval.get("hit_rate")
    first = retrieval.get("first_hit")

    if blame == "поиск" and hit == 1 and first == 1:
        return "судья винит поиск, но нужный кусок был первым"
    if blame == "ответ" and hit == 0:
        return "судья винит модель, но нужных кусков не нашлось вовсе"

    score = item.get("score")
    if blame == "нет" and isinstance(score, (int, float)):
        if score < 0.35:
            return "судья говорит «в порядке», но балл низкий"
        if score < 0.75 and item.get("missing"):
            return "судья говорит «в порядке», но перечислил нехватку"
    return ""


def _checks_summary(items: list[dict]) -> dict:
    """Сводка проверок, посчитанных скриптом."""
    rows = [i["checks"] for i in items if i.get("checks")]
    if not rows:
        return {}
    words = [r["words"] for r in rows]
    over = [i["id"] for i in items
            if i.get("checks") and i["checks"].get("over_limit")]
    forbidden = [i["id"] for i in items
                 if i.get("checks") and i["checks"].get("forbidden")]
    empty = [i["id"] for i in items if i.get("checks") and i["checks"].get("empty")]
    longer = []
    for item in items:
        check = item.get("checks") or {}
        if check.get("reference_words") and check["words"] > check["reference_words"] * 1.5:
            longer.append(item["id"])
    return {
        "words_avg": round(statistics.mean(words), 1) if words else None,
        "words_max": max(words) if words else None,
        "over_limit": over,
        "forbidden": forbidden,
        "empty": empty,
        "longer_than_reference": longer,
    }


def _blame_counts(items: list[dict]) -> dict[str, int]:
    """Сколько раз судья назвал виновником каждый слой."""
    counts: dict[str, int] = {}
    for item in items:
        blame = (item.get("blame") or "").strip()
        if blame:
            counts[blame] = counts.get(blame, 0) + 1
    return counts


def _collect_fixes(items: list[dict]) -> list[dict]:
    """Собирает советы судьи и склеивает одинаковые по смыслу.

    Группировка нужна, чтобы десяток похожих советов не занимал весь отчёт:
    «добавить про идентификаторы» и «добавить про идентификаторы каналов учёта»
    должны стать одной строкой с пометкой, сколько вопросов она закрывает.
    """
    groups: dict[str, dict] = {}
    for item in items:
        for advice in item.get("fix") or []:
            words = [w for w in re.findall(r"[\w\-]+", advice.lower()) if len(w) > 3]
            key = " ".join(sorted(words[:6])) or advice.lower()[:60]
            entry = groups.setdefault(key, {
                "text": advice,
                "count": 0,
                "ids": [],
                "blame": item.get("blame") or "",
            })
            entry["count"] += 1
            entry["ids"].append(item["id"])
            # Из двух похожих формулировок оставляем более длинную: она конкретнее.
            if len(advice) > len(entry["text"]):
                entry["text"] = advice
    return sorted(groups.values(), key=lambda x: (-x["count"], x["blame"]))


def write_markdown(report: dict, path: Path) -> None:
    summary = report["summary"]
    items = report["items"]
    lines: list[str] = []
    add = lines.append

    add("# Проверка качества ядра")
    add("")
    add(f"Набор: {summary['questions']} вопросов, прогонов на вопрос: {summary['runs']}.")
    if summary["multi_turn"]:
        add(f"Из них с контекстом диалога: {summary['multi_turn']}.")
    add("")

    block_rows = summary.get("blocks") or []
    if block_rows:
        add("## По блокам поведения")
        add("")
        add("Каждый блок проверяет своё поведение бота. Смотрите на свой блок,")
        add("если правите конкретную реакцию.")
        add("")
        add("| Блок | Что проверяет | Вопросов | Балл | Режим совпал |")
        add("|---|---|---|---|---|")
        for row in block_rows:
            mode = "—"
            if row["mode_total"]:
                mode = f"{row['mode_ok']}/{row['mode_total']}"
            add(f"| {row['block']} | {row['title']} | {row['count']} | "
                f"{_fmt(row['mean_score'])} | {mode} |")
        add("")

        wrong = [(row, row["wrong_modes"]) for row in block_rows if row["wrong_modes"]]
        if wrong:
            add("**Где режим не совпал с ожиданием** — бот повёл себя не так, как")
            add("задумано для блока. В скобках — что он выбрал вместо ожидаемого:")
            add("")
            for row, ids in wrong:
                add(f"- **{row['block']}**: {', '.join(ids)}")
            add("")

    add("## Итог")
    add("")
    add("| Показатель | Значение | Что значит |")
    add("|---|---|---|")
    add(f"| Средний балл | {_fmt(summary['mean_score'])} | 0.5 — на уровне эталона, 1.0 — предел |")
    add(f"| Медиана | {_fmt(summary['median_score'])} | половина ответов выше этого |")
    add(f"| Не хуже эталона | {_pct(summary['at_or_above_reference'])} | доля ответов с баллом 0.5 и выше |")
    add(f"| Лучше эталона | {_pct(summary['better_than_reference'])} | доля ответов заметно выше 0.5 |")
    add(f"| Хуже эталона | {_pct(summary['below_reference'])} | доля ответов ниже 0.45 |")
    add(f"| Разброс между прогонами | {_fmt(summary['mean_spread'])} | меньше — стабильнее |")
    add("")

    unscored = summary.get("unscored") or []
    if unscored:
        add(f"**Без оценки остались вопросы: {_ids_or_none(unscored)}.** "
            f"Судья не ответил даже после повтора. На средний балл они не влияют, "
            f"но и не улучшают картину — их стоит перепроверить отдельно.")
        add("")

    checks = summary.get("checks") or {}
    if checks:
        add("## Проверки скриптом")
        add("")
        add("Здесь модель не спрашивают: длину, пустые ответы и служебные слова")
        add("считает сам скрипт, поэтому эти цифры точные.")
        add("")
        add("| Проверка | Значение | Что значит |")
        add("|---|---|---|")
        add(f"| Слов в ответе, в среднем | {_fmt(checks.get('words_avg'), 1)} | "
            f"предел по условию кейса — {MAX_WORDS}, кроме резюме заявки |")
        add(f"| Самое длинное | {_fmt(checks.get('words_max'))} | самый длинный ответ набора |")
        add(f"| Длиннее предела | {_ids_or_none(checks.get('over_limit'))} | "
            f"эти ответы нарушают требование |")
        add(f"| Служебные слова | {_ids_or_none(checks.get('forbidden'))} | "
            f"«фрагмент», «база знаний» и подобное не должны видеть клиента |")
        add(f"| Пустые ответы | {_ids_or_none(checks.get('empty'))} | ответ не получился |")
        add(f"| В полтора раза длиннее эталона | {_ids_or_none(checks.get('longer_than_reference'))} | "
            f"возможно, растеклись мыслью |")
        add("")

    add("## Точность поиска")
    add("")
    add("| Показатель | Значение | Что значит |")
    add("|---|---|---|")
    add(f"| Доля нужных кусков | {_pct(summary['retrieval_precision'])} | из шести найденных столько реально нужны |")
    add(f"| Попадание в шестёрку | {_pct(summary['retrieval_hit_rate'])} | в скольких случаях хоть один нужный кусок найден |")
    add(f"| Первый нужный | {_fmt(summary['retrieval_first_hit_avg'])} | среднее место первого нужного куска |")
    add(f"| MRR | {_fmt(summary['retrieval_mrr'], 3)} | 1.0 — нужный всегда первый, ниже — глубже в списке |")
    add("")
    add("Если попадание в шестёрку низкое — виноват поиск. Если высокое, а балл низкий —")
    add("поиск нашёл нужное, но модель им не воспользовалась. Это разные поломки.")
    add("")

    blame = summary.get("blame") or {}
    if blame:
        add("## Где чинить")
        add("")
        add("Судья по каждой паре назвал слой, из-за которого ответ недотянул:")
        add("")
        add("| Слой | Вопросов | Что это значит |")
        add("|---|---|---|")
        meaning = {
            "поиск": "в кусках не было нужного — править поиск",
            "ответ": "нужное нашлось, но не попало в ответ — править подсказку модели",
            "режим": "выбран не тот режим ответа — править правила выбора",
            "данные": "нужного факта нет в базе знаний",
            "нет": "ответ в порядке",
        }
        for name, count in sorted(blame.items(), key=lambda kv: -kv[1]):
            add(f"| {BLAME_LABEL.get(name, name)} | {count} | {meaning.get(name, '')} |")
        add("")

    doubts = summary.get("blame_doubts") or []
    if doubts:
        add("## Где судья, возможно, ошибся")
        add("")
        add("Здесь слово судьи расходится с цифрами. Проверьте эти пары глазами:")
        add("")
        for doubt in doubts:
            add(f"- Вопрос {doubt['id']}: {doubt['reason']}")
        add("")

    fixes = summary.get("fixes") or []
    if fixes:
        add("## Что предлагает судья")
        add("")
        add("Советы собраны по всем вопросам. В скобках — какие пары закроет правка.")
        add("")
        for entry in fixes:
            ids = ", ".join(entry["ids"][:8])
            more = "" if len(entry["ids"]) <= 8 else " и другие"
            add(f"- **{BLAME_LABEL.get(entry['blame'], 'Разное')}:** {entry['text']} "
                f"({ids}{more})")
        add("")

    add("## По вопросам")
    add("")
    add("| Вопрос | Блок | Балл | Режим | Слов | Нужных кусков | Чинить | Время |")
    add("|---|---|---|---|---|---|---|---|")
    for item in items:
        retrieval = item["retrieval"] or {}
        check = item.get("checks") or {}
        mark = "да" if item["multi_turn"] else ""
        number = f"{item['id']}{'*' if mark else ''}"
        precision = retrieval.get("relevant")
        total = retrieval.get("chunks")
        share = f"{precision}/{total}" if total else "—"
        words = check.get("words")
        words_cell = f"{words}!" if check.get("over_limit") else _fmt(words)
        expected = item.get("expected_mode") or ""
        mode_cell = item["mode"] or "—"
        if expected and item["mode"] != expected:
            mode_cell = f"{mode_cell} (ждали {expected})"
        add(f"| {number} | {item.get('block') or '—'} | {_fmt(item['score'])} | "
            f"{mode_cell} | {words_cell} | {share} | "
            f"{BLAME_LABEL.get(item.get('blame'), '—') if item.get('blame') else '—'} | "
            f"{_fmt((item['elapsed_ms'] or 0) / 1000, 1)} с |")
    add("")
    add(f"Значком `*` отмечены вопросы с контекстом диалога, `!` — ответ длиннее "
        f"{MAX_WORDS} слов.")
    add("")

    weak = [i for i in items if isinstance(i["score"], (int, float)) and i["score"] < 0.45]
    if weak:
        add("## Что чинить в первую очередь")
        add("")
        for item in sorted(weak, key=lambda x: x["score"]):
            add(f"### Вопрос {item['id']} — балл {_fmt(item['score'])}")
            add("")
            add(f"Почему: {item['why'] or 'без пояснения'}")
            if item["missing"]:
                add(f"Не хватило: {', '.join(item['missing'])}")
            if item["errors"]:
                add(f"Ошибки: {', '.join(item['errors'])}")
            if item.get("blame"):
                add(f"Чинить: {BLAME_LABEL.get(item['blame'], item['blame'])}")
            for advice in item.get("fix") or []:
                add(f"- {advice}")
            retrieval = item["retrieval"] or {}
            if retrieval:
                add(f"Поиск: нужных кусков {retrieval.get('relevant')} из {retrieval.get('chunks')}, "
                    f"первый нужный — {_fmt(retrieval.get('first_hit'))}.")
            add("")

    add("## Разбор по вопросам")
    add("")
    for item in items:
        add(f"### {item['id']}. {_short(item['question'], 120)}")
        add("")
        add(f"**Балл:** {_fmt(item['score'])}"
            + (f" (разброс {_fmt(item['score_min'])}–{_fmt(item['score_max'])})"
               if item["score_spread"] else "")
            + f" · **Режим:** {item['mode'] or '—'}"
            + (f" · {item['reason']}" if item["reason"] else ""))
        add("")
        if item["products"]:
            add(f"**Продукты:** {', '.join(item['products'])}")
            add("")
        if item["q_ctx"] and item["q_ctx"] != item["q_last"]:
            add(f"**Запрос для поиска:** {_short(item['q_ctx'], 400)}")
            add("")
        add(f"**Наш ответ:** {item['answer'] or '(пусто)'}")
        add("")
        add(f"**Эталон:** {item['reference'] or '(нет)'}")
        add("")
        if item.get("note"):
            add(f"**Заметка к паре:** {item['note']}")
            add("")
        if item["why"]:
            add(f"**Оценка:** {item['why']}")
            add("")
        if item.get("blame"):
            add(f"**Чинить:** {BLAME_LABEL.get(item['blame'], item['blame'])}")
            add("")
        if item.get("fix"):
            add("**Советы:**")
            add("")
            for advice in item["fix"]:
                add(f"- {advice}")
            add("")
        if item["sources"]:
            add("**Найденные куски:**")
            add("")
            for rank, source in enumerate(item["sources"], start=1):
                flag = "+" if rank in set(item.get("relevant_chunks") or []) else "−"
                used = " использован" if source.get("used") else ""
                add(f"{rank}. [{flag}] {_fmt(source.get('score'), 3)} · "
                    f"{source.get('path') or source.get('doc')}"
                    f" ({source.get('doc')} · {source.get('lines')}){used}")
            add("")

    path.write_text("\n".join(lines), encoding="utf-8")


def _short(text: str, limit: int) -> str:
    flat = " ".join((text or "").split())
    return flat if len(flat) <= limit else flat[:limit - 1] + "…"


def _pct(value) -> str:
    return "—" if value is None else f"{value * 100:.0f}%"


def _ids_or_none(ids) -> str:
    """Список номеров вопросов строкой или прочерк, если список пуст."""
    if not ids:
        return "нет"
    return ", ".join(str(x) for x in ids)


HISTORY_PATH = HERE / "history.jsonl"


def _history_row(report: dict) -> dict:
    """Одна строка истории: короткая сводка прогона без разбора по вопросам."""
    summary = report["summary"]
    meta = report["meta"]
    return {
        "when": meta.get("created_at"),
        "mean_score": summary.get("mean_score"),
        "retrieval_precision": summary.get("retrieval_precision"),
        "retrieval_mrr": summary.get("retrieval_mrr"),
        "questions": summary.get("questions"),
        "repeat": summary.get("runs"),
        "judge_model": meta.get("judge_model"),
        "llm_model": meta.get("llm_model"),
        "elapsed_s": meta.get("elapsed_total_s"),
        "blocks": {
            row["block"]: row["mean_score"] for row in (summary.get("blocks") or [])
        },
        "over_limit": (summary.get("checks") or {}).get("over_limit") or [],
        "unscored": summary.get("unscored") or [],
    }


def append_history(report: dict, path: Path = HISTORY_PATH) -> None:
    """Дописывает строку в историю прогонов. История — построчный JSON."""
    row = _history_row(report)
    with io.open(path, "a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_history(path: Path = HISTORY_PATH) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in io.open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def write_history_report(rows: list[dict], history_path: Path = HISTORY_PATH) -> None:
    """Таблица сравнения прогонов рядом с историей: history.md.

    Пишется отдельным файлом, а не поверх history.jsonl: иначе таблица
    затирала бы сами данные, из которых строится.
    """
    path = history_path.with_suffix(".md")
    lines: list[str] = []
    add = lines.append
    add("# История прогонов")
    add("")
    if not rows:
        add("Пока пусто: сделайте прогон, и здесь появится первая строка.")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return

    add(f"Всего прогонов: {len(rows)}. Новые внизу.")
    add("")

    first, last = rows[0], rows[-1]
    add("## Что изменилось за всё время")
    add("")
    add("| Показатель | Первый | Последний | Разница |")
    add("|---|---|---|---|")
    for key, title, digits in (
        ("mean_score", "Средний балл", 2),
        ("retrieval_precision", "Доля нужных кусков", 2),
        ("retrieval_mrr", "MRR поиска", 3),
    ):
        before, after = first.get(key), last.get(key)
        delta = ""
        if isinstance(before, (int, float)) and isinstance(after, (int, float)):
            diff = after - before
            delta = f"{diff:+.{digits}f}"
        add(f"| {title} | {_fmt(before, digits)} | {_fmt(after, digits)} | {delta or '—'} |")
    add("")

    add("## Все прогоны")
    add("")
    add("| Когда | Вопросов | Балл | Поиск | MRR | Время |")
    add("|---|---|---|---|---|---|")
    for row in rows:
        add(f"| {row.get('when') or '—'} | {row.get('questions') or '—'} | "
            f"{_fmt(row.get('mean_score'))} | {_fmt(row.get('retrieval_precision'))} | "
            f"{_fmt(row.get('retrieval_mrr'), 3)} | "
            f"{_fmt(row.get('elapsed_s'), 0)} с |")
    add("")

    blocks = sorted({name for row in rows for name in (row.get("blocks") or {})})
    if blocks:
        add("## Баллы по блокам")
        add("")
        add("| Блок | " + " | ".join(r.get("when", "")[5:16] for r in rows) + " |")
        add("|---" * (len(rows) + 1) + "|")
        for name in blocks:
            cells = [_fmt((row.get("blocks") or {}).get(name)) for row in rows]
            add(f"| {name} | " + " | ".join(cells) + " |")
        add("")

    path.write_text("\n".join(lines), encoding="utf-8")


def write_answers_csv(items: list[dict], path: Path) -> None:
    with io.open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, quoting=csv.QUOTE_ALL, lineterminator="\n")
        writer.writerow(["id", "answer"])
        for item in items:
            writer.writerow([item["id"], " ".join((item["answer"] or "").split())])


# ---------------------------------------------------------------- запуск

def main() -> int:
    parser = argparse.ArgumentParser(description="Проверка качества ядра на наборе вопросов")
    parser.add_argument("--cases", type=Path, default=CASES_DIR,
                        help="папка с файлами пар «вопрос — эталон»")
    parser.add_argument("--kb", type=Path, default=KB_ZIP)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--repeat", type=int, default=1, help="сколько прогонов на вопрос")
    parser.add_argument("--limit", type=int, default=0, help="взять первые N вопросов")
    parser.add_argument("--only", default="", help="id через запятую")
    parser.add_argument("--workers", type=int, default=8,
                        help="сколько пар проверять одновременно (1 — по одной)")
    parser.add_argument("--no-judge", action="store_true",
                        help="без оценок, только след поиска")
    parser.add_argument("--no-chunks", action="store_true",
                        help="не показывать судье куски: дешевле, но без разбора поиска")
    parser.add_argument("--no-history", action="store_true",
                        help="не дописывать прогон в историю")
    parser.add_argument("--history", action="store_true",
                        help="показать историю прогонов и выйти")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    # Показать историю и выйти: ни движок, ни ключи для этого не нужны.
    if args.history:
        rows = read_history()
        write_history_report(rows, HISTORY_PATH)
        print(f"Прогонов в истории: {len(rows)}")
        print(f"Таблица: {HISTORY_PATH.with_suffix('.md')}")
        for row in rows[-10:]:
            print(f"  {row.get('when')}  балл {_fmt(row.get('mean_score'))}  "
                  f"поиск {_fmt(row.get('retrieval_precision'))}  "
                  f"вопросов {row.get('questions')}")
        return 0

    cases = read_cases(args.cases)
    if args.only:
        wanted = {x.strip() for x in args.only.split(",") if x.strip()}
        cases = [c for c in cases if c["id"] in wanted]
    if args.limit:
        cases = cases[:args.limit]
    if not cases:
        log.error("В папке %s нет пар «вопрос — эталон»", args.cases)
        return 2

    questions = [(c["id"], c["question"]) for c in cases]
    references = {c["id"]: c["reference"] for c in cases}
    notes = {c["id"]: c["note"] for c in cases if c["note"]}
    # Блок и ожидаемый режим кладём рядом с заметкой: так их видит сборка отчёта.
    for case in cases:
        notes[f"{case['id']}:block"] = case["block"]
        if case["expected_mode"]:
            notes[f"{case['id']}:mode"] = case["expected_mode"]

    blocks = {}
    for case in cases:
        blocks[case["block"]] = blocks.get(case["block"], 0) + 1
    log.info("Вопросов: %d, прогонов: %d, с эталоном: %d",
             len(cases), args.repeat,
             sum(1 for c in cases if c["reference"]))
    log.info("Блоки: %s", ", ".join(f"{k} — {v}" for k, v in blocks.items()))

    if not args.kb.is_file():
        log.error("Не найдена база знаний: %s", args.kb)
        return 2

    from config import Config
    from engine import Engine
    from llm import LLMClient

    cfg = Config.from_env()
    judge = Judge(cfg)
    if not args.no_judge and not judge.ready:
        log.warning("Судья не настроен: оценки не выставляются. "
                    "Впишите ключ и модель в начале evaluate.py.")

    engine = Engine(cfg, LLMClient(cfg))
    log.info("Загрузка базы знаний…")
    engine.load(str(args.kb))

    workers = args.workers if args.workers > 0 else min(8, max(1, len(cases)))
    started_all = time.perf_counter()
    log.info("Вопросов: %d, одновременно: %d", len(cases), workers)

    runs: list[dict[str, dict]] = []
    for attempt in range(1, args.repeat + 1):
        log.info("Прогон %d из %d", attempt, args.repeat)
        runs.append(run_once(engine, questions, references, workers))
        log.info("Прогон %d готов за %.0f с", attempt, time.perf_counter() - started_all)

    # Один запрос к судье на пару: он видит вопрос, запрос, куски и ответ сразу.
    # Так он может сказать, что именно чинить, а не только поставить балл.
    if not args.no_judge:
        log.info("Оценка ответов: %d пар, одновременно %d…",
                 sum(len(r) for r in runs), workers)

        def judge_one(pair: tuple[dict, str, dict]) -> tuple[dict, dict]:
            run, qid, record = pair
            if not record.get("answer"):
                return record, {}
            return record, judge.score(
                record["question"], references.get(qid, ""), record["answer"],
                record.get("q_ctx") or record.get("q_last") or "",
                [] if args.no_chunks else (record.get("sources") or []),
                record.get("mode") or "",
            )

        tasks = [(run, qid, record) for run in runs for qid, record in run.items()]
        for record, verdict in parallel_map(judge_one, tasks, workers):
            if verdict:
                record["judge"] = verdict
        log.info("Оценка готова за %.0f с", time.perf_counter() - started_all)

    for run in runs:
        for record in run.values():
            record["retrieval"] = retrieval_metrics(record)

    meta = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "cases_dir": str(args.cases.name),
        "case_files": [c["file"] for c in cases],
        "repeat": args.repeat,
        "judge_model": JUDGE_MODEL if judge.ready else None,
        "llm_model": cfg.llm_model,
        "kb": str(args.kb.name),
        "elapsed_total_s": round(time.perf_counter() - started_all, 1),
    }
    totals = [r.get("elapsed_ms", 0) for r in runs[0].values()]
    meta["elapsed_avg_s"] = round(statistics.mean(totals) / 1000, 1) if totals else None

    report = build_report(runs, questions, references, judge, meta, notes)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    write_markdown(report, args.out / "report.md")
    write_answers_csv(report["items"], args.out / "answers.csv")

    # История: строка за прогон и общая таблица сравнения рядом с ней.
    if not args.no_history:
        append_history(report)
        write_history_report(read_history(), HISTORY_PATH)
        log.info("История: %d прогонов в %s", len(read_history()), HISTORY_PATH.name)

    summary = report["summary"]
    log.info("Готово: средний балл %s, поиск %s, отчёт в %s",
             _fmt(summary["mean_score"]), _pct(summary["retrieval_precision"]), args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
