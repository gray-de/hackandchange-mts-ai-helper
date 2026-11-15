import re
from dataclasses import dataclass

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

_LEAD_RE = re.compile(r"заявк|позвон|свяж|расч[её]т|оценк", re.I)


@dataclass
class FakeSource:
    chunk_id: str
    doc: str
    path: list
    line_start: int
    line_end: int
    score: float | None
    used: bool


@dataclass
class FakeReply:
    text: str
    mode: str
    products: list
    sources: list
    timings_ms: dict
    tokens: dict
    suggest_lead: bool = False
    debug: dict | None = None


class FakeEngine:
    """Подставное ядро: ни базы знаний, ни LLM. Форма ответа такая же, как у engine.Reply."""

    llm = None  # без LLM резюме заявки строится простым способом

    def reply(self, messages, debug=False) -> FakeReply:
        last = next((m.content for m in reversed(messages) if m.role == "user"), "")
        wants_lead = bool(_LEAD_RE.search(last))
        return FakeReply(
            text="Лучше обсудить со специалистом." if wants_lead else f"Ответ на: {last}",
            mode="HANDOFF" if wants_lead else "ANSWER",
            products=["askue"],
            sources=[FakeSource("fake-001", "fake.md", ["Раздел"], 1, 5, 1.0, True)],
            timings_ms={"retrieval": 1.0, "generation": 2.0, "total": 3.0},
            tokens={"prompt": 10, "completion": 5},
            suggest_lead=wants_lead,
            debug={
                "q_last": last,
                "q_ctx": last,
                "reason": "тест",
                "missing_slots": [],
                "sources": ["fake.md › Раздел: 1.0 [использован]"],
                "guard": [],
                "dense_used": False,
                "index_mode": "TEST",
            },
        )


class RecordingEngine(FakeEngine):
    """Отвечает числом реплик, которые увидело ядро: по нему видно, течёт ли контекст."""

    def reply(self, messages, debug=False):
        reply = super().reply(messages, debug)
        reply.text = f"history={len(messages)}"
        return reply


class FailingEngine:
    llm = None

    def reply(self, messages, debug=False):
        raise RuntimeError("LLM is down")


class ErrorModeEngine(FakeEngine):
    """Ядро вернуло запасной ответ (mode=ERROR), как при сбое LLM."""

    def reply(self, messages, debug=False):
        reply = super().reply(messages, debug)
        reply.text = "Не удалось подготовить ответ автоматически."
        reply.mode = "ERROR"
        reply.suggest_lead = False
        return reply


class FakeLLM:
    def chat(self, messages, max_tokens, temperature):
        return "Клиент хочет снизить счета за электричество. Объект: склад.", {}


class EngineWithLLM(FakeEngine):
    llm = FakeLLM()


@pytest.fixture
def make_client(tmp_path):
    clients: list[TestClient] = []

    def _make(engine=None) -> TestClient:
        settings = Settings(
            database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
            auto_create_tables=True,
            leads_txt_path=str(tmp_path / "leads.txt"),
            _env_file=None,
        )
        client = TestClient(create_app(settings, engine or FakeEngine()))
        client.__enter__()  # запускает lifespan
        clients.append(client)
        return client

    yield _make
    for client in clients:
        client.__exit__(None, None, None)


@pytest.fixture
def client(make_client):
    return make_client()


def new_session(client: TestClient) -> str:
    response = client.post("/api/sessions")
    assert response.status_code == 201
    return response.json()["session_id"]
