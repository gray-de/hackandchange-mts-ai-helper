from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select

from app.db import LeadRow, MessageRow, SessionRow, utcnow
from app.deps import get_runtime
from app.runtime import Runtime
from app.schemas import (
    DebugInfo,
    LeadOut,
    MessageOut,
    SessionDetail,
    SessionOut,
    SessionSummary,
    SessionUpdate,
)

router = APIRouter(prefix="/api/sessions", tags=["sessions"])


@router.post("", response_model=SessionOut, status_code=201)
async def create_session(rt: Runtime = Depends(get_runtime)) -> SessionOut:
    """Начало диалога: пустой контекст, новый session_id."""
    async with rt.sessionmaker() as db:
        row = SessionRow(id=str(uuid4()))
        db.add(row)
        await db.commit()
        return SessionOut(session_id=row.id, created_at=row.created_at)


@router.patch("/{session_id}", response_model=SessionOut)
async def update_session(
    session_id: UUID, body: SessionUpdate, rt: Runtime = Depends(get_runtime)
) -> SessionOut:
    """Закрыть диалог: он остаётся в архиве, писать в него больше нельзя.

    Кнопка «Новый диалог»: PATCH старого диалога с {"closed": true}, затем POST /api/sessions.
    Повторное закрытие ничего не меняет.
    """
    sid = str(session_id)
    async with rt.locks.get(sid):
        async with rt.sessionmaker() as db:
            row = await db.get(SessionRow, sid)
            if row is None:
                raise HTTPException(404, "Сессия не найдена")
            if row.closed_at is None:
                row.closed_at = utcnow()
                await db.commit()
            return SessionOut(session_id=row.id, created_at=row.created_at, closed_at=row.closed_at)


@router.get("", response_model=list[SessionSummary])
async def list_sessions(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    rt: Runtime = Depends(get_runtime),
) -> list[SessionSummary]:
    """История всех диалогов, включая те, где заявки не было."""
    async with rt.sessionmaker() as db:
        sessions = (
            await db.scalars(
                select(SessionRow).order_by(SessionRow.created_at.desc()).limit(limit).offset(offset)
            )
        ).all()
        ids = [s.id for s in sessions]
        counts = {
            sid: n
            for sid, n in (
                await db.execute(
                    select(MessageRow.session_id, func.count())
                    .where(MessageRow.session_id.in_(ids))
                    .group_by(MessageRow.session_id)
                )
            ).all()
        }
        leads = {
            sid: lead_id
            for sid, lead_id in (
                await db.execute(
                    select(LeadRow.session_id, LeadRow.id).where(LeadRow.session_id.in_(ids))
                )
            ).all()
        }
    return [
        SessionSummary(
            session_id=s.id,
            created_at=s.created_at,
            closed_at=s.closed_at,
            message_count=counts.get(s.id, 0),
            lead_id=leads.get(s.id),
        )
        for s in sessions
    ]


@router.get("/{session_id}", response_model=SessionDetail)
async def get_session(
    session_id: UUID,
    debug: bool = Query(False, description="Добавить отладку к ответам бота"),
    rt: Runtime = Depends(get_runtime),
) -> SessionDetail:
    sid = str(session_id)
    async with rt.sessionmaker() as db:
        session = await db.get(SessionRow, sid)
        if session is None:
            raise HTTPException(404, "Сессия не найдена")
        messages = (
            await db.scalars(
                select(MessageRow).where(MessageRow.session_id == sid).order_by(MessageRow.id)
            )
        ).all()
        lead = await db.scalar(select(LeadRow).where(LeadRow.session_id == sid))
        return SessionDetail(
            session_id=session_id,
            created_at=session.created_at,
            closed_at=session.closed_at,
            lead=LeadOut.model_validate(lead) if lead else None,
            messages=[
                MessageOut(
                    id=m.id,
                    role=m.role,
                    content=m.content,
                    mode=m.mode,
                    latency_ms=m.latency_ms,
                    suggest_lead=(m.meta or {}).get("suggest_lead"),
                    created_at=m.created_at,
                    # Источники и имена файлов видны только в режиме отладки (требование R8)
                    debug=DebugInfo(**m.meta) if debug and m.meta else None,
                )
                for m in messages
            ],
        )
