"""Разбор таблиц pandoc «simple table» (спецификация, раздел 4).

Как пишет pandoc (проверено на базе знаний):
  - таблица отбита отступом (строки начинаются с пробела); строки без отступа -
    это текст или горизонтальные линии, таблицами они не являются;
  - строка колонок - строка дефисов с двумя и более отрезками; по ней
    определяются границы колонок;
  - над строкой колонок может стоять заголовок (одна или несколько строк),
    а над ним - верхняя рамка;
  - нижняя рамка необязательна: без неё таблица заканчивается на последней
    строке с отступом;
  - если между записями есть пустые строки, запись состоит из строк до пустой;
    если пустых строк внутри таблицы нет, каждая строка - отдельная запись
    (строка без текста в первой колонке продолжает предыдущую запись).

Каждая запись превращается в строку вида «Заголовок: значение; ...».
"""
from __future__ import annotations

import re
from dataclasses import dataclass

DASH_LINE = re.compile(r"^\s*-{3,}(?:\s+-{3,})*\s*$")
DEFAULT_LABELS_3 = ("Показатель", "Значение", "Оговорка")
FIRST_COLUMN_FALLBACK = "Параметр"


@dataclass
class TableRow:
    text: str         # например: 'Показатель: X; Значение: Y; Оговорка: Z'
    line_start: int   # номер строки в файле, с 1
    line_end: int


@dataclass
class Table:
    start: int        # первая строка таблицы (с 0), включая заголовок и верхнюю рамку
    end: int          # последняя строка таблицы (с 0)
    rows: list[TableRow]


def _is_dash(line: str) -> bool:
    return bool(DASH_LINE.match(line))


def _indented(line: str) -> bool:
    return line[:1] in (" ", "\t") and bool(line.strip())


def _spans(dash_line: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in re.finditer(r"-+", dash_line)]


def _cells(line: str, starts: list[int]) -> list[str]:
    cells = []
    for k, start in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else None
        cells.append(line[start:end].strip())
    return cells


def _body_end(lines: list[str], column_line: int) -> tuple[int, int | None]:
    """Возвращает (последняя строка тела, индекс нижней рамки или None).

    Тело идёт, пока строки с отступом (пустые строки внутри допустимы).
    Нижняя рамка - строка дефисов с отступом, за которой нет строки с отступом
    (или идёт другая строка дефисов - верхняя рамка следующей таблицы).
    """
    n = len(lines)
    last = column_line
    j = column_line + 1
    while j < n:
        line = lines[j]
        if not line.strip():
            j += 1
            continue
        if not _indented(line):
            break
        if _is_dash(line):
            k = j + 1
            while k < n and not lines[k].strip():
                k += 1
            if k >= n or not _indented(lines[k]) or _is_dash(lines[k]):
                return j - 1 if last < j else last, j
        else:
            last = j
        j += 1
    return last, None


def _parse(lines: list[str], column_line: int) -> Table | None:
    starts = [s for s, _ in _spans(lines[column_line])]
    ncol = len(starts)
    if ncol < 2:
        return None

    # Заголовок: отступные строки непосредственно над строкой колонок.
    header_idx: list[int] = []
    k = column_line - 1
    while k >= 0 and _indented(lines[k]) and not _is_dash(lines[k]):
        header_idx.insert(0, k)
        k -= 1
    start = header_idx[0] if header_idx else column_line
    # Верхняя рамка: строка дефисов над заголовком.
    if k >= 0 and _is_dash(lines[k]) and _indented(lines[k]):
        start = k

    last, bottom = _body_end(lines, column_line)
    end = bottom if bottom is not None else last

    if header_idx:
        header_cells = [_cells(lines[h], starts) for h in header_idx]
        labels = []
        for c in range(ncol):
            label = " ".join(row[c] for row in header_cells if row[c])
            if not label:
                label = FIRST_COLUMN_FALLBACK if c == 0 else f"Колонка {c + 1}"
            labels.append(label)
    else:
        labels = list(DEFAULT_LABELS_3) if ncol == 3 else [f"Колонка {c + 1}" for c in range(ncol)]

    # Тело: строки после строки колонок до конца таблицы (включая последнюю строку,
    # если нижней рамки нет).
    stop = end if bottom is not None else end + 1
    body = [j for j in range(column_line + 1, stop) if lines[j].strip() and not _is_dash(lines[j])]
    has_blank = any(not lines[j].strip() for j in range(column_line + 1, stop))

    records: list[list[int]] = []
    if has_blank:                       # записи разделены пустыми строками
        current: list[int] = []
        for j in range(column_line + 1, stop):
            if not lines[j].strip() or _is_dash(lines[j]):
                if current:
                    records.append(current)
                current = []
            else:
                current.append(j)
        if current:
            records.append(current)
    else:                               # каждая строка - запись; пустая первая колонка - продолжение
        for j in body:
            first = _cells(lines[j], starts)[0]
            if first or not records:
                records.append([j])
            else:
                records[-1].append(j)

    rows: list[TableRow] = []
    for record in records:
        cells = [_cells(lines[j], starts) for j in record]
        values = [" ".join(p for p in (row[c] for row in cells) if p) for c in range(ncol)]
        text = "; ".join(f"{labels[c]}: {v}" for c, v in enumerate(values) if v)
        if text:
            rows.append(TableRow(text=text, line_start=record[0] + 1, line_end=record[-1] + 1))
    return Table(start=start, end=end, rows=rows)


def extract_tables(lines: list[str]) -> tuple[list[Table], set[int]]:
    """Находит таблицы. Возвращает таблицы и множество строк, принадлежащих им."""
    tables: list[Table] = []
    masked: set[int] = set()
    for i, line in enumerate(lines):
        if i in masked or not _indented(line) or not _is_dash(line):
            continue
        if len(_spans(line)) < 2:
            continue
        table = _parse(lines, i)
        if table is None:
            continue
        tables.append(table)
        masked.update(range(table.start, table.end + 1))
    return tables, masked
