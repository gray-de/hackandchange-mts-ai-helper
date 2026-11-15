import asyncio
import logging
import time
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select

from app.db import MessageRow, SessionRow
from app.deps import get_runtime
from app.rag import make_message
from app.runtime import Runtime
from app.schemas import DebugInfo, MessageCreate, ReplyOut
from app.services.reply import build_debug

router = APIRouter(prefix="/api/sessions", tags=["messages"])
log = logging.getLogger(__name__)


@router.post("/{session_id}/messages", response_model=ReplyOut, status_code=201)
async def create_message(
    session_id: UUID, body: MessageCreate, rt: Runtime = Depends(get_runtime)
) -> ReplyOut:
    """Сообщение клиента в диалог. В ответе реплика консультанта."""
    if rt.engine is None:
        if rt.engine_status == "loading":
            raise HTTPException(503, "Консультант загружается, повторите через несколько секунд")
        raise HTTPException(503, "Консультант недоступен")

    sid = str(session_id)
    async with rt.locks.get(sid):
        # 1. Читаем историю и сразу отпускаем соединение с БД:
        #    пока консультант думает, оно никому не мешает.
        async with rt.sessionmaker() as db:
            session = await db.get(SessionRow, sid)
            if session is None:
                raise HTTPException(404, "Сессия не найдена: создайте диалог через POST /api/sessions")
            if session.closed_at is not None:
                raise HTTPException(409, "Диалог завершён: начните новый через POST /api/sessions")
            rows = (
                await db.scalars(
                    select(MessageRow).where(MessageRow.session_id == sid).order_by(MessageRow.id)
                )
            ).all()
            history = [make_message(r.role, r.content) for r in rows]
        history.append(make_message("user", body.message))

        # 2. Ядро блокирующее (httpx, time.sleep), поэтому запускаем его в потоке.
        #    debug=True всегда: отладку сохраняем в БД, клиенту отдаём только по запросу.
        started = time.perf_counter()
        loop = asyncio.get_running_loop()
        try:
            reply = await asyncio.wait_for(
                loop.run_in_executor(rt.pool, rt.engine.reply, history, True),
                timeout=rt.settings.engine_timeout_s,
            )
        except asyncio.TimeoutError:
            raise HTTPException(504, "Консультант не ответил вовремя, попробуйте ещё раз")
        except Exception:
            log.exception("engine.reply failed (session=%s)", sid)
            raise HTTPException(502, "Ошибка консультанта, попробуйте ещё раз")
        latency_ms = round((time.perf_counter() - started) * 1000, 1)

        # 3. Сохраняем обе реплики одной транзакцией.
        debug = build_debug(reply, latency_ms)
        suggest_lead = bool(reply.suggest_lead)
        async with rt.sessionmaker() as db:
            db.add(MessageRow(session_id=sid, role="user", content=body.message))
            answer = MessageRow(
                session_id=sid,
                role="assistant",
                content=reply.text,
                mode=reply.mode,
                latency_ms=latency_ms,
                meta={**debug, "suggest_lead": suggest_lead},
            )
            db.add(answer)
            await db.commit()
            message_id = answer.id

    return ReplyOut(
        session_id=session_id,
        message_id=message_id,
        text=reply.text,
        mode=reply.mode,
        suggest_lead=suggest_lead,
        debug=DebugInfo(**debug) if body.debug else None,
    )
