import asyncio
import weakref


class SessionLocks:
    """Один запрос за раз в рамках одного диалога (без гонок при двойной отправке).

    Работает внутри одного процесса, поэтому uvicorn запускаем с одним воркером.
    """

    def __init__(self) -> None:
        self._locks: weakref.WeakValueDictionary[str, asyncio.Lock] = (
            weakref.WeakValueDictionary()
        )

    def get(self, session_id: str) -> asyncio.Lock:
        lock = self._locks.get(session_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[session_id] = lock
        return lock
