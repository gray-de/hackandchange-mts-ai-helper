"""Чтение knowledge-base.zip: берём только .md и .txt файлы, всё в памяти.

Архив не распаковывается на диск: это проще и безопаснее, а файлы маленькие.
"""
from __future__ import annotations

import hashlib
import logging
import posixpath
import zipfile
from dataclasses import dataclass

log = logging.getLogger(__name__)
TEXT_EXTENSIONS = (".md", ".txt")


@dataclass(frozen=True)
class KBFile:
    path: str   # путь внутри архива, например '20-products/23-solar.md'
    text: str   # содержимое в UTF-8 с переводами строк '\n'


def load_kb(zip_path: str) -> list[KBFile]:
    """Возвращает все текстовые файлы базы знаний, отсортированные по пути."""
    files: list[KBFile] = []
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            name = info.filename
            if info.is_dir() or "__MACOSX" in name:
                continue
            base = posixpath.basename(name)
            if base.startswith(".") or not name.lower().endswith(TEXT_EXTENSIONS):
                continue
            raw = archive.read(info)
            text = raw.decode("utf-8-sig", errors="replace")
            text = text.replace("\r\n", "\n").replace("\r", "\n")
            files.append(KBFile(path=name, text=text))
    files.sort(key=lambda f: f.path)
    log.info("База знаний: %d текстовых файлов", len(files))
    return files


def fingerprint(files: list[KBFile]) -> str:
    """Отпечаток базы знаний (для диагностики и для проверки кэша)."""
    digest = hashlib.sha1()
    for f in files:
        digest.update(f.path.encode("utf-8"))
        digest.update(f.text.encode("utf-8"))
    return digest.hexdigest()[:12]
