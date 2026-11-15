"""Пакетный запуск для платформы (спецификация, раздел 10).

Платформа запускает этот файл в рабочем каталоге и передаёт
DATA_DIR, LLM_BASE_URL, LLM_API_KEY, LLM_MODEL и остальные переменные.
На выходе - submission.csv с колонками id,answer.

Защиты:
  - submission.csv пишется сразу с запасными ответами (на случай тайм-аута),
    затем перезаписывается итоговыми;
  - ошибка одного вопроса даёт запасной ответ, остальные продолжаются;
  - общий дедлайн DEADLINE_SEC: всё не успевшее получает запасной ответ.
"""
from __future__ import annotations

import csv
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, wait

from config import Config
from guard import FALLBACK_TEXT

log = logging.getLogger("solution")
QUESTION_FILES = ("questions.csv", "train.csv")
KB_FILES = ("knowledge-base.zip", "knowledge_base.zip", "kb.zip")
MAX_ANSWER_CHARS = 10_000
MAX_WORKERS_LIMIT = 8


def _find(data_dir: str, names: tuple[str, ...]) -> str | None:
    for name in names:
        path = os.path.join(data_dir, name)
        if os.path.isfile(path):
            return path
    return None


def read_questions(path: str) -> list[tuple[str, str]]:
    """Список (id, вопрос). Повторы id отбрасываем, пустые строки пропускаем."""
    seen: set[str] = set()
    result: list[tuple[str, str]] = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            qid = (row.get("id") or "").strip()
            question = row.get("question") or ""
            if not qid or qid in seen:
                continue
            seen.add(qid)
            result.append((qid, question))
    return result


def clean_answer(text: str) -> str:
    """G5: переводы строк - пробелом, длина не больше лимита платформы."""
    flat = " ".join((text or "").replace("\r", " ").replace("\n", " ").split())
    flat = flat or FALLBACK_TEXT
    return flat[:MAX_ANSWER_CHARS]


def write_submission(path: str, answers: dict[str, str], order: list[str]) -> None:
    """Пишет ровно два столбца id,answer в UTF-8, каждая строка - один ID."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write("id,answer\n")
        writer = csv.writer(f, quoting=csv.QUOTE_ALL, lineterminator="\n")
        for qid in order:
            writer.writerow([qid, clean_answer(answers.get(qid, ""))])
    os.replace(tmp, path)


def _answer_one(engine, qid: str, question: str) -> tuple[str, str]:
    try:
        return qid, engine.reply_text(question)
    except Exception:
        log.exception("Вопрос %s: ошибка, запасной ответ", qid)
        return qid, FALLBACK_TEXT


def run_batch(engine, questions: list[tuple[str, str]], cfg: Config) -> dict[str, str]:
    """Обрабатывает вопросы параллельно, уважая общий дедлайн."""
    answers: dict[str, str] = {}
    workers = min(max(1, cfg.max_workers), MAX_WORKERS_LIMIT)
    deadline = time.monotonic() + cfg.deadline_sec
    executor = ThreadPoolExecutor(max_workers=workers)
    futures = [executor.submit(_answer_one, engine, qid, q) for qid, q in questions]
    done, not_done = wait(futures, timeout=max(0.0, deadline - time.monotonic()))
    for future in done:
        qid, text = future.result()
        answers[qid] = text
    if not_done:
        log.warning("Дедлайн: %d вопросов без ответа, пишу запасные", len(not_done))
    executor.shutdown(wait=False, cancel_futures=True)
    return answers


def main() -> int:
    logging.basicConfig(
        level=logging.DEBUG if os.environ.get("DEBUG") == "1" else logging.INFO,
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = Config.from_env()
    started = time.monotonic()
    data_dir = cfg.data_dir

    questions_path = _find(data_dir, QUESTION_FILES)
    kb_path = _find(data_dir, KB_FILES)
    out_path = os.path.join(os.getcwd(), "submission.csv")

    questions = read_questions(questions_path) if questions_path else []
    order = [qid for qid, _ in questions]
    if not questions:
        log.error("Вопросы не найдены в %s", data_dir)
    write_submission(out_path, {}, order)            # защита от тайм-аута

    engine = None
    if questions and kb_path:
        try:
            from engine import Engine
            from llm import LLMClient

            engine = Engine(cfg, LLMClient(cfg))
            engine.load(kb_path)
        except Exception:
            log.exception("Движок не загрузился, все ответы будут запасными")
    else:
        log.error("База знаний не найдена в %s", data_dir)

    answers = run_batch(engine, questions, cfg) if engine else {}
    write_submission(out_path, answers, order)
    log.info("Готово за %.0f с: %d вопросов, %d ответов", time.monotonic() - started,
             len(order), len(answers))
    return 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)   # не ждём фоновые потоки, которые могли остаться после дедлайна
