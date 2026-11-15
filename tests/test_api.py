from pathlib import Path
from uuid import uuid4

from tests.conftest import (
    EngineWithLLM,
    ErrorModeEngine,
    FailingEngine,
    RecordingEngine,
    new_session,
)


def send(client, sid, message, debug=False):
    return client.post(f"/api/sessions/{sid}/messages", json={"message": message, "debug": debug})


def test_health_reports_engine_status(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "engine": "ready"}
    assert "x-process-time-ms" in response.headers


def test_message_roundtrip_saves_history_in_order(client):
    sid = new_session(client)
    first = send(client, sid, "Привет")
    assert first.status_code == 201
    assert first.json()["mode"] == "ANSWER"
    send(client, sid, "Как снизить счета?")

    detail = client.get(f"/api/sessions/{sid}").json()
    assert [m["role"] for m in detail["messages"]] == ["user", "assistant", "user", "assistant"]
    assert detail["messages"][0]["content"] == "Привет"
    assert detail["messages"][1]["mode"] == "ANSWER"
    assert detail["messages"][1]["latency_ms"] >= 0


def test_unknown_session_returns_404(client):
    assert send(client, str(uuid4()), "Привет").status_code == 404
    assert client.get(f"/api/sessions/{uuid4()}").status_code == 404
    assert client.patch(f"/api/sessions/{uuid4()}", json={"closed": True}).status_code == 404


def test_blank_message_returns_422(client):
    sid = new_session(client)
    for message in ("", "   "):
        assert send(client, sid, message).status_code == 422


def test_debug_is_returned_only_when_requested(client):
    sid = new_session(client)
    assert send(client, sid, "Привет").json()["debug"] is None

    debug = send(client, sid, "Ещё раз", debug=True).json()["debug"]
    assert debug["mode"] == "ANSWER"
    assert debug["q_last"] == "Ещё раз"
    assert debug["sources"][0]["doc"] == "fake.md"
    assert debug["timings_ms"]["retrieval"] >= 0


def test_history_hides_sources_unless_debug_requested(client):
    sid = new_session(client)
    send(client, sid, "Привет")
    plain = client.get(f"/api/sessions/{sid}").json()["messages"][1]
    assert plain["debug"] is None
    with_debug = client.get(f"/api/sessions/{sid}", params={"debug": True}).json()["messages"][1]
    assert with_debug["debug"]["sources"][0]["used"] is True


def test_suggest_lead_comes_from_the_engine(client):
    sid = new_session(client)
    assert send(client, sid, "Привет").json()["suggest_lead"] is False
    answer = send(client, sid, "Можете перезвонить и сделать расчёт?").json()
    assert answer["suggest_lead"] is True
    assert answer["mode"] == "HANDOFF"


def test_closing_a_session_archives_it_and_new_dialog_starts_clean(make_client):
    client = make_client(RecordingEngine())
    old = new_session(client)
    send(client, old, "раз")
    assert send(client, old, "два").json()["text"] == "history=3"

    closed = client.patch(f"/api/sessions/{old}", json={"closed": True})
    assert closed.status_code == 200
    assert closed.json()["closed_at"] is not None
    assert client.patch(f"/api/sessions/{old}", json={"closed": True}).status_code == 200  # повтор безопасен

    fresh = new_session(client)
    assert send(client, fresh, "раз").json()["text"] == "history=1"  # контекст пуст
    assert send(client, old, "три").status_code == 409               # старый диалог закрыт

    sessions = {s["session_id"]: s for s in client.get("/api/sessions").json()}
    assert sessions[old]["message_count"] == 4 and sessions[old]["closed_at"] is not None
    assert sessions[fresh]["message_count"] == 2 and sessions[fresh]["closed_at"] is None


def test_session_can_only_be_closed_not_reopened(client):
    sid = new_session(client)
    assert client.patch(f"/api/sessions/{sid}", json={"closed": False}).status_code == 422


def test_lead_is_created_once_with_normalized_phone(client):
    sid = new_session(client)
    send(client, sid, "Хочу снизить счета за электричество на складе")

    created = client.post(
        "/api/leads",
        json={"session_id": sid, "phone": "8 999 123-45-67", "name": "Иван Иванов", "company": ""},
    )
    assert created.status_code == 201
    assert created.json()["summary"]

    leads = client.get("/api/leads").json()
    assert len(leads) == 1
    assert leads[0]["phone"] == "+79991234567"
    assert leads[0]["name"] == "Иван Иванов"
    assert leads[0]["company"] is None  # пустая строка стала null
    assert client.get(f"/api/leads/{leads[0]['id']}").status_code == 200
    assert client.get(f"/api/sessions/{sid}").json()["lead"]["id"] == created.json()["lead_id"]

    duplicate = client.post("/api/leads", json={"session_id": sid, "phone": "+7 999 123-45-67"})
    assert duplicate.status_code == 409
    assert duplicate.json()["detail"]["lead_id"] == created.json()["lead_id"]


def test_lead_requires_valid_phone_and_existing_session(client):
    sid = new_session(client)
    assert client.post("/api/leads", json={"session_id": sid, "phone": "12345"}).status_code == 422
    assert client.post("/api/leads", json={"session_id": sid}).status_code == 422
    unknown = client.post("/api/leads", json={"session_id": str(uuid4()), "phone": "+79991234567"})
    assert unknown.status_code == 404
    assert client.get("/api/leads/999").status_code == 404


def test_lead_summary_uses_llm_when_available(make_client):
    client = make_client(EngineWithLLM())
    sid = new_session(client)
    send(client, sid, "Хочу снизить счета за электричество")
    created = client.post("/api/leads", json={"session_id": sid, "phone": "+79991234567"}).json()
    assert created["summary"] == "Клиент хочет снизить счета за электричество. Объект: склад."


def test_lead_is_written_to_text_file(client, tmp_path):
    sid = new_session(client)
    send(client, sid, "Привет")
    client.post("/api/leads", json={"session_id": sid, "phone": "+79991234567", "company": "Ромашка"})
    text = Path(tmp_path / "leads.txt").read_text(encoding="utf-8")
    assert "+79991234567" in text and "Ромашка" in text


def test_engine_failure_returns_502_and_saves_nothing(make_client):
    client = make_client(FailingEngine())
    sid = new_session(client)
    assert send(client, sid, "Привет").status_code == 502
    assert client.get(f"/api/sessions/{sid}").json()["messages"] == []


def test_fallback_reply_from_engine_is_kept(make_client):
    client = make_client(ErrorModeEngine())
    sid = new_session(client)
    answer = send(client, sid, "Привет")
    assert answer.status_code == 201
    assert answer.json()["mode"] == "ERROR"
    assert len(client.get(f"/api/sessions/{sid}").json()["messages"]) == 2


def test_message_returns_503_while_engine_is_loading(client):
    sid = new_session(client)
    rt = client.app.state.rt
    rt.engine, rt.engine_status = None, "loading"
    assert send(client, sid, "Привет").status_code == 503
    assert client.get("/health").json()["engine"] == "loading"
