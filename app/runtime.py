from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from sqlalchemy.ext.asyncio import async_sessionmaker

from app.config import Settings
from app.services.locks import SessionLocks


@dataclass
class Runtime:
    """Общие объекты приложения: создаются один раз при старте."""

    settings: Settings
    sessionmaker: async_sessionmaker
    locks: SessionLocks
    pool: ThreadPoolExecutor        # потоки для блокирующего ядра
    engine: Any = None              # объект с методом reply(messages, debug)
    engine_status: str = "loading"  # loading | ready | failed
