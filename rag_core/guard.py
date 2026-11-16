"""Пост-проверка ответа (спецификация, раздел 8, G1-G5, и R9 - запрещённые имена).

G1. Число с единицей подтверждается парой «значение + единица» из базы или диалога;
    число без единицы - значением, и только от 10. Так «6 млн» не подтверждает «6 лет».
    Если нет - один исправляющий вызов модели; если и после него нет - предложение с числом удаляется.
G2. Убираем имена файлов, маркеры [n], слово «фрагмент».
R9. Блоклист из файла blocklist.txt: бренды, подрядчики, клиенты и внутренние термины.
    Бренд или клиент заменяется обобщением, внутренний термин - удаляет предложение.
G3. Длина больше 170 слов - только запись в лог.
G4. Пустой ответ - запасной текст.
G5. Переводы строк заменяются пробелом (это делает solution.py при записи CSV).
G6. Вопрос о цене (или режим HANDOFF): суммы и расценки из ответа убираем -
     цену называет специалист (пункт 10 KNOWN_ISSUES.md).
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
# Единицы измерения. Проверяем не число само по себе, а пару «число + единица»:
# иначе «6 млн рублей» в диалоге подтверждало «окупаемость 6 лет» (пункт 3
# KNOWN_ISSUES.md). Падежи («года», «месяцев», «процентов») и формы
# («%»/«процент») приводим к одной канонической единице.
UNIT_WORDS = (
    r"%|₽|руб(?:\.)?(?:л\w*)?|миллион\w*|млн|тысяч\w*|тыс\.?"
    r"|кВт\s*[·•]\s*ч|кВтч|МВт\s*[·•]\s*ч|МВтч"
    r"|кВт|КВт|квт|МВт|мвт|Ватт\w*|Вт"
    r"|лет|год\w*|месяц\w*|процент\w*"
    r"|час\w*|сутк\w*|дн\w*|недел\w*"
    r"|м\s*2|м²|квадрат\w*|шт\w*|штук\w*"
)
NUMBER_RE = re.compile(
    rf"(?<![\w.,])(\d{{1,3}}(?:[ \xa0]\d{{3}})+|\d+)(?:[.,](\d+))?\s*({UNIT_WORDS})?",
    re.I,
)
# Канонические единицы; порядок важен — составные идут раньше простых.
UNIT_CANON = (
    (re.compile(r"%|процент", re.I), "процент"),
    (re.compile(r"₽|руб", re.I), "руб"),
    (re.compile(r"млн|миллион", re.I), "млн"),
    (re.compile(r"тысяч|тыс", re.I), "тыс"),
    (re.compile(r"квт\s*[·•]\s*ч|квтч", re.I), "квтч"),
    (re.compile(r"мвт\s*[·•]\s*ч|мвтч", re.I), "мвтч"),
    (re.compile(r"квт", re.I), "квт"),
    (re.compile(r"мвт", re.I), "мвт"),
    (re.compile(r"ватт|^вт$", re.I), "вт"),
    (re.compile(r"лет|год", re.I), "год"),
    (re.compile(r"месяц", re.I), "месяц"),
    (re.compile(r"час", re.I), "час"),
    (re.compile(r"сутк", re.I), "сутки"),
    (re.compile(r"дн", re.I), "дни"),
    (re.compile(r"недел", re.I), "неделя"),
    (re.compile(r"м\s*2|м²|квадрат", re.I), "м2"),
    (re.compile(r"шт|штук", re.I), "шт"),
)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
WORD_LIMIT = 170
DROP = None   # признак «удалить предложение целиком»

# G6: цена в ответе. Число вместе с деньгами или расценкой за мощность убираем
# (вместе со словами «примерно», «от», «в год»), чтобы реплика не рассыпалась.
PRICE_SPAN_RE = re.compile(
    r"(?<![\w.,])(?:примерно|около|приблизительно|порядка|свыше|от|до)?\s*"
    r"\d[\d\s ]*"
    r"(?:(?:\s*(?:млн|тыс\.?)\s*)?(?:руб(?:лей|ля|ль|ли)?|₽)"
    r"|(?:\s*(?:млн|тыс\.?)\s*)?за\s+(?:кило)?ватт)"
    r"(?:\s*[.,/]*\s*(?:за\s+)?(?:кило)?ватт"
    r"|\s*[.,]*\s*в\s+(?:год|месяц|неделю|сутки))?",
    re.I,
)
PRICE_LEFTOVER_RE = re.compile(r"\bруб(?:л\w*)?\b|₽|\bза\s+(?:кило)?ватт\b", re.I)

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


def _canon_unit(raw: str | None) -> str | None:
    """Приводит единицу к каноническому виду: «года» и «лет» -> «год»."""
    if not raw:
        return None
    for pattern, name in UNIT_CANON:
        if pattern.search(raw):
            return name
    return raw.lower()


def _numbers(text: str) -> list[tuple[float, str | None]]:
    """Пары (значение, единица) для всех чисел текста."""
    found = []
    for m in NUMBER_RE.finditer(text):
        integer = m.group(1).replace(" ", "").replace("\xa0", "")
        fraction = m.group(2)
        value = float(f"{integer}.{fraction}") if fraction else float(integer)
        found.append((value, _canon_unit(m.group(3))))
    return found


def source_pairs(text: str) -> set[tuple[float, str | None]]:
    """Пары «число + единица» из базы и диалога — по ним проверяем ответ."""
    return set(_numbers(text))


def source_values(text: str) -> set[float]:
    """Все значения из базы и диалога (для чисел без единицы)."""
    return {value for value, _ in _numbers(text)}


def _derived_values(sources: set[tuple[float, str | None]]) -> set[float]:
    """Числа, которые получаются делением двух величин с одной единицей.

    Нужны для честного расчёта: «вложения 12 млн, экономия 1,5 млн» ->
    «окупаемость 8 лет» (пункт 3 KNOWN_ISSUES.md).
    """
    by_unit: dict[str, list[float]] = {}
    for value, unit in sources:
        if unit:
            by_unit.setdefault(unit, []).append(value)
    derived: set[float] = set()
    for values in by_unit.values():
        for a in values:
            for b in values:
                if a > 0 and b > 0:
                    derived.add(round(a / b, 2))
    return derived


def unsupported_numbers(answer: str,
                        sources: set[tuple[float, str | None]]) -> list[float]:
    """Числа ответа, которых нет в базе и диалоге.

    Число с единицей подтверждается парой «значение + единица»: «6 млн» не
    подтверждает «6 лет». Число без единицы проверяем только от 10 — иначе
    пришлось бы требовать подтверждения для «3 приборов».
    """
    values_only = {value for value, _ in sources}
    units = {unit for _, unit in sources if unit}
    derived = _derived_values(sources)
    bad: list[float] = []
    for value, unit in _numbers(answer):
        if unit is None:
            if value >= 10 and value not in values_only and value not in derived \
                    and value not in bad:
                bad.append(value)
            continue
        if (value, unit) in sources:
            continue
        if value in derived and unit in units:
            continue
        if value not in bad:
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

def check(answer: str, sources: set[tuple[float, str | None]], cfg: Config,
          fix: Callable[[str, list[float]], str] | None,
          mode: str = "", price: bool = False) -> tuple[str, dict]:
    """Проверяет ответ. Возвращает (текст, флаги для отладки).

    `sources` - пары «число + единица» из базы и диалога.
    `mode` - режим из gate.decide, `price` - вопрос просит цену. В этих
    случаях суммы и расценки из ответа убираем (G6): цену называет специалист.
    """
    flags: dict = {"fixed": False, "dropped": 0, "words": 0, "blocked": [],
                   "price_scrubbed": False}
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

        if price or mode == "HANDOFF":                 # G6
            scrubbed = PRICE_SPAN_RE.sub("", text)
            scrubbed = PRICE_LEFTOVER_RE.sub("", scrubbed)
            if scrubbed != text:
                flags["price_scrubbed"] = True
            text = scrubbed
        text = clean(text)

    if not text.strip():                               # G4
        flags["empty"] = True
        return FALLBACK_TEXT, flags

    flags["words"] = len(text.split())
    if flags["words"] > WORD_LIMIT:                    # G3: только лог
        log.info("Ответ длиннее %d слов (%d)", WORD_LIMIT, flags["words"])
    return text, flags
