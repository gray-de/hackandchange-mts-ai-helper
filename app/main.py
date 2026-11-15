import asyncio
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.config import Settings, get_settings
from app.db import Base
from app.rag import build_rag_engine
from app.routers import leads, messages, sessions
from app.runtime import Runtime
from app.services.locks import SessionLocks

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger(__name__)


def _dumps(value) -> str:
    # Кириллица в JSON-колонках хранится читаемо, а не в виде \uXXXX
    return json.dumps(value, ensure_ascii=False)


async def _load_rag(rt: Runtime) -> None:
    """Загрузка базы знаний и индекса в фоне: пока она идёт, /health отвечает, а чат даёт 503."""
    try:
        engine = await asyncio.to_thread(build_rag_engine, rt.settings)
    except Exception:
        log.exception("Консультант не загрузился (проверьте KB_PATH, ключи LLM и логи выше)")
        rt.engine_status = "failed"
    else:
        rt.engine, rt.engine_status = engine, "ready"
        log.info("Консультант готов")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings: Settings = app.state.settings
    # pool_pre_ping: отбрасывает «мёртвые» соединения (например, после перезапуска БД)
    db_engine = create_async_engine(settings.database_url, pool_pre_ping=True, json_serializer=_dumps)
    if settings.auto_create_tables:
        async with db_engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    rt = Runtime(
        settings=settings,
        sessionmaker=async_sessionmaker(db_engine, expire_on_commit=False),
        locks=SessionLocks(),
        pool=ThreadPoolExecutor(max_workers=settings.engine_workers, thread_name_prefix="engine"),
    )
    app.state.rt = rt

    loader = None
    injected = app.state.injected_engine
    if injected is not None:
        rt.engine, rt.engine_status = injected, "ready"
    else:
        loader = asyncio.create_task(_load_rag(rt))

    try:
        yield
    finally:
        if loader is not None and not loader.done():
            loader.cancel()
        rt.pool.shutdown(wait=False, cancel_futures=True)
        await db_engine.dispose()


def create_app(settings: Settings | None = None, engine=None) -> FastAPI:
    """engine: готовый консультант (для тестов). Без него грузится ядро из rag_core."""
    app = FastAPI(title="Energytool AI-консультант: API чата", version="0.2.0", lifespan=lifespan)
    app.state.settings = settings or get_settings()
    app.state.injected_engine = engine

    @app.middleware("http")
    async def timing(request: Request, call_next):
        started = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Process-Time-ms"] = f"{(time.perf_counter() - started) * 1000:.1f}"
        return response

    app.add_middleware(
        CORSMiddleware,
        allow_origins=app.state.settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Process-Time-ms"],
    )

    app.include_router(sessions.router)
    app.include_router(messages.router)
    app.include_router(leads.router)

    @app.get("/health", tags=["service"])
    async def health(request: Request) -> dict[str, str]:
        rt: Runtime = request.app.state.rt
        return {"status": "ok", "engine": rt.engine_status}

    # Интерфейс чата отдаёт тот же сервер: один адрес, без CORS и второй сборки.
    # Монтируется последним, чтобы не перехватывать /api и /health.
    ui_dir = Path(__file__).resolve().parent.parent / "web" / "static"
    if ui_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(ui_dir), html=True), name="ui")
    else:
        log.warning("Интерфейс не найден: %s (страница чата будет недоступна)", ui_dir)

    return app


app = create_app()
