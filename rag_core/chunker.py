"""Нарезка markdown на чанки (спецификация, раздел 4).

Правила простые:
  1. Единица - текст под заголовком H1-H3. Заголовки вложены друг в друга,
     поэтому у каждого чанка есть «хлебные крошки» (path), например
     ['Солнечные электростанции', 'Частые вопросы', 'Сколько это стоит'].
  2. Каждый вопрос из «Частых вопросов» остаётся одним чанком.
  3. Длиннее 1500 символов - режем по абзацам до 1200, заголовок повторяем.
  4. Строки таблиц - отдельные чанки; таблица из текста раздела исключается.
  5. Разделы «Факты...», «Чего утверждать нельзя», «Что мы не делаем» -
     тип rules: в поиск не попадают, а попадают в пакет правил продукта.
"""
from __future__ import annotations

import posixpath
import re
from dataclasses import dataclass

from kb_loader import KBFile
from tables import extract_tables

MAX_SECTION = 1500
PART_SIZE = 1200
MIN_TEXT = 5
PATH_SEP = " › "
FAQ_TITLE = "Частые вопросы"
RULE_TITLES = (
    "Факты, которые можно утверждать",
    "Чего утверждать нельзя",
    "Что мы не делаем",
)
# Продукт определяем по первым двум цифрам имени файла.
PRODUCT_BY_PREFIX = {
    "00": "reference",
    "10": "energy",
    "11": "energy",
    "12": "energy",
    "13": "energy",
    "14": "energy",
    "15": "energy",
    "16": "energy",
    "17": "energy",
    "20": "general",
    "21": "orem",
    "22": "askue",
    "23": "solar",
    "24": "losses",
    "25": "meter_reading",
    "26": "general",
}
HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")


@dataclass
class Chunk:
    id: str
    doc: str            # имя файла, только для отладки
    product: str        # orem | askue | solar | losses | meter_reading | general | energy | reference
    kind: str           # section | faq | table_row | rules
    path: list[str]     # заголовки от верхнего уровня до текущего
    line_start: int
    line_end: int
    text: str           # оригинальный текст, он попадает в ответ модели
    search_text: str    # путь + текст, по нему строится поиск


def product_for(doc_path: str) -> str:
    prefix = posixpath.basename(doc_path)[:2]
    return PRODUCT_BY_PREFIX.get(prefix, "general")


def _kind(path: list[str], is_table: bool) -> str:
    if any(title in RULE_TITLES for title in path):
        return "rules"
    if is_table:
        return "table_row"
    if any(FAQ_TITLE in title for title in path):
        return "faq"
    return "section"


def _split_lines(block: str, limit: int) -> list[str]:
    """Режет блок по строкам так, чтобы каждый кусок был не длиннее limit."""
    pieces: list[str] = []
    current = ""
    for line in block.split("\n"):
        while len(line) > limit:              # строка длиннее лимита
            if current:
                pieces.append(current)
                current = ""
            pieces.append(line[:limit])
            line = line[limit:]
        if current and len(current) + 1 + len(line) > limit:
            pieces.append(current)
            current = line
        else:
            current = f"{current}\n{line}" if current else line
    if current:
        pieces.append(current)
    return pieces


def _split_long(text: str, heading: str) -> list[str]:
    """Режет длинный раздел на части; в каждой части повторяем заголовок."""
    if len(text) <= MAX_SECTION:
        return [text]
    body = text[len(heading):].strip("\n") if heading and text.startswith(heading) else text
    limit = PART_SIZE - (len(heading) + 2 if heading else 0)

    pieces: list[str] = []
    for block in re.split(r"\n\s*\n", body):
        block = block.strip()
        if not block:
            continue
        if len(block) <= limit:
            pieces.append(block)
        else:
            pieces.extend(_split_lines(block, limit))

    parts: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + 2 + len(piece) > limit:
            parts.append(current)
            current = piece
        else:
            current = f"{current}\n\n{piece}" if current else piece
    if current:
        parts.append(current)

    return [f"{heading}\n\n{part}" if heading else part for part in parts]


def _search_text(path: list[str], text: str) -> str:
    return f"{PATH_SEP.join(path)}\n{text}" if path else text


def _chunk_file(f: KBFile) -> list[Chunk]:
    doc = posixpath.basename(f.path)
    product = product_for(f.path)
    lines = f.text.split("\n")
    tables, masked = extract_tables(lines)
    table_by_start = {t.start: t for t in tables}

    out: list[Chunk] = []

    def add(path: list[str], text: str, line_start: int, line_end: int, is_table: bool) -> None:
        if len(text.strip()) < MIN_TEXT:
            return
        kind = _kind(path, is_table)
        out.append(Chunk(
            id=f"{doc}:{line_start}:{len(out)}",
            doc=doc,
            product=product,
            kind=kind,
            path=list(path),
            line_start=line_start,
            line_end=line_end,
            text=text,
            search_text=_search_text(path, text),
        ))

    stack: list[tuple[int, str]] = []   # (уровень, заголовок) - хлебные крошки
    titles: list[str] = []
    heading = ""                         # строка заголовка текущего раздела
    section_path: list[str] = []
    buf: list[str] = []
    buf_start = 1
    buf_end = 1

    def flush() -> None:
        """Закрывает текущий раздел и добавляет его чанки."""
        if not buf:
            return
        text = "\n".join(buf).strip("\n")
        body = text[len(heading):].strip() if heading and text.startswith(heading) else text
        if not body:                     # заголовок без текста (раздел-контейнер)
            return
        for part in _split_long(text, heading):
            add(section_path, part, buf_start, buf_end, is_table=False)

    for idx, line in enumerate(lines):
        lineno = idx + 1
        if idx in table_by_start:
            for row in table_by_start[idx].rows:
                add(titles, row.text, row.line_start, row.line_end, is_table=True)
            continue
        if idx in masked:
            continue
        match = HEADING_RE.match(line)
        if match and len(match.group(1)) <= 3:
            flush()
            level = len(match.group(1))
            title = match.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            titles = [t for _, t in stack]
            section_path = list(titles)
            heading = line.strip()
            buf = [heading]
            buf_start = buf_end = lineno
        else:
            if not buf:
                buf_start = lineno
            buf.append(line)
            buf_end = lineno
    flush()
    return out


def build_chunks(files: list[KBFile]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for f in files:
        chunks.extend(_chunk_file(f))
    return chunks
