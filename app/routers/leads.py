import asyncio
import logging

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select

from app.db import LeadRow, MessageRow, SessionRow
from app.deps import get_runtime
from app.rag import make_message
from app.runtime import Runtime
from app.schemas import LeadCreate, LeadCreated, LeadOut
from app.services.leadfile import append_lead_txt
from app.services.summary import fallback_summary, make_summary

router = APIRouter(prefix="/api/leads", tags=["leads"])
log = logging.getLogger(__name__)


@router.post("", response_model=LeadCreated, status_code=201)
async def create_lead(body: LeadCreate, rt: Runtime = Depends(get_runtime)) -> LeadCreated:
    """Заявка менеджеру: контакты + резюме диалога. Обязателен только телефон.

    Заявка создаётся всегда: если LLM не смогла составить резюме, оно строится без модели.
    """
    sid = str(body.session_id)
    async with rt.locks.get(sid):
        async with rt.sessionmaker() as db:
            if await db.get(SessionRow, sid) is None:
                raise HTTPException(404, "Сессия не найдена")
            existing = await db.scalar(select(LeadRow.id).where(LeadRow.session_id == sid))
            if existing is not None:
                raise HTTPException(
                    409, {"message": "Заявка по этому диалогу уже создана", "lead_id": existing}
                )
            rows = (
                await db.scalars(
                    select(MessageRow).where(MessageRow.session_id == sid).order_by(MessageRow.id)
                )
            ).all()
        history = [make_message(r.role, r.content) for r in rows]
        products = next(
            ((r.meta or {}).get("products", []) for r in reversed(rows) if r.role == "assistant"), []
        )

        loop = asyncio.get_running_loop()
        try:
            summary = await asyncio.wait_for(
                loop.run_in_executor(
                    rt.pool, make_summary, getattr(rt.engine, "llm", None), history, products
                ),
                timeout=rt.settings.summary_timeout_s,
            )
        except Exception:
            log.exception("Резюме не получено вовремя, беру простое (session=%s)", sid)
            summary = fallback_summary(history, products)

        async with rt.sessionmaker() as db:
            row = LeadRow(
                session_id=sid,
                name=body.name,
                phone=body.phone,
                company=body.company,
                summary=summary,
            )
            db.add(row)
            await db.commit()
            lead_id, created_at = row.id, row.created_at

    await asyncio.to_thread(
        append_lead_txt,
        rt.settings.leads_txt_path, lead_id, created_at, body.name, body.phone, body.company, summary,
    )
    return LeadCreated(lead_id=lead_id, summary=summary)


@router.get("", response_model=list[LeadOut])
async def list_leads(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    rt: Runtime = Depends(get_runtime),
) -> list[LeadOut]:
    """Заявки для менеджера, от новых к старым."""
    async with rt.sessionmaker() as db:
        rows = (
            await db.scalars(select(LeadRow).order_by(LeadRow.id.desc()).limit(limit).offset(offset))
        ).all()
        return [LeadOut.model_validate(r) for r in rows]


@router.get("/{lead_id}", response_model=LeadOut)
async def get_lead(lead_id: int, rt: Runtime = Depends(get_runtime)) -> LeadOut:
    async with rt.sessionmaker() as db:
        row = await db.get(LeadRow, lead_id)
        if row is None:
            raise HTTPException(404, "Заявка не найдена")
        return LeadOut.model_validate(row)
