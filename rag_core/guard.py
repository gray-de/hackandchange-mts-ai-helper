"""Пост-проверка ответа (спецификация, раздел 8, G1-G5, и R9 - запрещённые имена).

G1. Числа (от 10 или с единицами измерения) должны быть в базе или в диалоге.
    Если нет - один исправляющий вызов модели; если и после него нет - предложение с числом удаляется.
G2. Убираем имена файлов, маркеры [n], слово «фрагмент».
R9. Блоклист из файла blocklist.txt: бренды, подрядчики, клиенты и внутренние термины.
    Бренд или клиент заменяется обобщением, внутренний термин - удаляет предложение.
G3. Длина больше 170 слов - только запись в лог.
G4. Пустой ответ - запасной текст.
G5. Переводы строк заменяются пробелом (это делает solution.py при записи CSV).
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

from config import Config

log = logging.getLogger(__name__)
FALLBACK_TEXT = (
    "Не удалось подготовить ответ автоматически. Чтобы уточнить детали, "
    "оставьте контакт, и специалист свяжется с вами."
)
THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
FILE_RE = re.compile(r"\b[\w\-]+\.(?:md|txt|csv|zip|docx|pdf)\b", re.I)
MARK_RE = re.compile(r"\[\d+\]")
FRAGMENT_WORD_RE = re.compile(r"\bфрагмент\w*", re.I)
NUMBER_RE = re.compile(
    r"(?<![\w.,])(\d{1,3}(?:[  ]\d{3})+|\d+)(?:[.,](\d+))?"
    r"(?:\s*(%|кВт·ч|кВтч|квт|мвт|кВт|МВт|лет|год|руб|млн|тыс|Вт)(?![а-яa-z]))?",
    re.I,
)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
WORD_LIMIT = 170
DROP = None   # признак «удалить предложение целиком»

# Заголовок раздела блоклиста -> замена по умолчанию для терминов из раздела.
CATEGORY_REPLACEMENTS = [
    ("производител", "один из производителей"),
    ("подрядчик", "подрядчик"),
    ("клиент", "один из клиентов"),
    ("внутрен", DROP),
]


@dataclass(frozen=True)
class BlockTerm:
    term: str
    pattern: re.Pattern
    replacement: str | None   # None = удалить предложение


def _numbers(text: str) -> list[tuple[float, bool]]:
    """Пары (значение, есть_ли_единица) для всех чисел в тексте."""
    found = []
    for m in NUMBER_RE.finditer(text):
        integer = m.group(1).replace(" ", "").replace(" ", "")
        fraction = m.group(2)
        value = float(f"{integer}.{fraction}") if fraction else float(integer)
        found.append((value, bool(m.group(3))))
    return found


def source_values(text: str) -> set[float]:
    """Все числа из базы и диалога, чтобы сравнивать с ответом."""
    return {value for value, _ in _numbers(text)}


def unsupported_numbers(answer: str, sources: set[float]) -> list[float]:
    bad = []
    for value, has_unit in _numbers(answer):
        if (value >= 10 or has_unit) and value not in sources and value not in bad:
            bad.append(value)
    return bad


def clean(text: str) -> str:
    """G2: убирает служебные вставки модели."""
    text = THINK_RE.sub("", text or "")
    text = FILE_RE.sub("", text)
    text = MARK_RE.sub("", text)
    text = FRAGMENT_WORD_RE.sub("", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)
    return text.strip()


def _drop_sentences(text: str, predicate: Callable[[str], bool]) -> str:
    sentences = SENTENCE_SPLIT_RE.split(text)
    return " ".join(s for s in sentences if not predicate(s)).strip()


# ---------- R9: блоклист ----------

def _make_term(term: str, replacement: str | None) -> BlockTerm:
    """Правила поиска (раздел «пример» в блоклисте):
    - термин с заглавной буквы ищем с учётом регистра (Delta != delta);
    - границы слов: SMA не срабатывает внутри smazka;
    - русские слова длиннее 4 букв ищем по основе (Меркурий -> Меркури, Меркурия, ...)."""
    body = re.escape(term)
    stemmed = bool(re.search(r"[а-яё]", term, re.I)) and term.isalpha() and len(term) >= 5
    if stemmed:
        body = re.escape(term[:-2]) + r"\w*"
    flags = 0 if term[:1].isupper() else re.IGNORECASE
    tail = "" if stemmed else r"(?!\w)"
    return BlockTerm(term=term, pattern=re.compile(rf"(?<!\w){body}{tail}", flags),
                     replacement=replacement)


def parse_blocklist(text: str) -> list[BlockTerm]:
    """Разбирает blocklist.txt. Строка «Термин => замена» переопределяет замену раздела."""
    terms: list[BlockTerm] = []
    category_replacement: str | None = DROP
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            title = line.lstrip("#").strip().lower()
            category_replacement = DROP
            for keyword, replacement in CATEGORY_REPLACEMENTS:
                if keyword in title:
                    category_replacement = replacement
            continue
        term, _, override = line.partition("=>")
        replacement = override.strip() if override.strip() else category_replacement
        terms.append(_make_term(term.strip(), replacement))
    terms.sort(key=lambda t: -len(t.term))     # длинные фразы раньше коротких
    return terms


@lru_cache(maxsize=4)
def _load_terms(path: str, extra: tuple[str, ...]) -> tuple[BlockTerm, ...]:
    terms: list[BlockTerm] = []
    try:
        with open(path, encoding="utf-8-sig") as f:
            terms = parse_blocklist(f.read())
    except OSError:
        log.warning("Блоклист не найден (%s), проверка R9 отключена для файла", path)
    # Дополнительные термины из переменной BLOCKLIST - удаляют предложение.
    terms += [_make_term(word, DROP) for word in extra]
    return tuple(terms)


def apply_blocklist(text: str, terms) -> tuple[str, list[str]]:
    """Заменяет или удаляет запрещённые термины. Возвращает (текст, найденные термины)."""
    hits: list[str] = []
    for item in terms:
        if not item.pattern.search(text):
            continue
        hits.append(item.term)
        if item.replacement is None:
            text = _drop_sentences(text, lambda s, p=item.pattern: bool(p.search(s)))
        else:
            text = item.pattern.sub(item.replacement, text)
    return text, hits


# ---------- основная проверка ----------

def check(answer: str, sources: set[float], cfg: Config,
          fix: Callable[[str, list[float]], str] | None) -> tuple[str, dict]:
    """Проверяет ответ. Возвращает (текст, флаги для отладки)."""
    flags: dict = {"fixed": False, "dropped": 0, "words": 0, "blocked": []}
    text = clean(answer)
    if not text:
        flags["empty"] = True
        return FALLBACK_TEXT, flags

    if cfg.use_guard:
        bad = unsupported_numbers(text, sources)
        if bad and fix is not None:                    # G1: один исправляющий вызов
            try:
                repaired = clean(fix(text, bad))
                if repaired:
                    text = repaired
                    flags["fixed"] = True
            except Exception:
                log.warning("Исправляющий вызов не удался")
            bad = unsupported_numbers(text, sources)
        if bad:                                        # G1: убираем предложения с числами
            before = len(SENTENCE_SPLIT_RE.split(text))
            text = _drop_sentences(
                text, lambda s: any(v in bad for v, _ in _numbers(s)),
            )
            flags["dropped"] = before - len(SENTENCE_SPLIT_RE.split(text)) if text else before

        terms = _load_terms(cfg.blocklist_path, tuple(cfg.blocklist))
        text, blocked = apply_blocklist(text, terms)   # R9
        flags["blocked"] = blocked
        text = clean(text)

    if not text.strip():                               # G4
        flags["empty"] = True
        return FALLBACK_TEXT, flags

    flags["words"] = len(text.split())
    if flags["words"] > WORD_LIMIT:                    # G3: только лог
        log.info("Ответ длиннее %d слов (%d)", WORD_LIMIT, flags["words"])
    return text, flags
