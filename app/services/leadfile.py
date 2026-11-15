import logging
from datetime import datetime
from pathlib import Path

log = logging.getLogger(__name__)


def append_lead_txt(path: str, lead_id: int, created_at: datetime, name: str | None,
                    phone: str, company: str | None, summary: str) -> None:
    """Дописывает заявку в человекочитаемый файл. Ошибка записи не фатальна."""
    if not path:
        return
    block = (
        f"Заявка №{lead_id} от {created_at:%Y-%m-%d %H:%M} UTC\n"
        f"Телефон: {phone}\n"
        f"ФИО: {name or '-'}\n"
        f"Компания: {company or '-'}\n"
        f"Резюме: {summary}\n"
        f"{'-' * 40}\n"
    )
    try:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as f:
            f.write(block)
    except OSError:
        log.exception("Не удалось записать заявку в %s", path)
