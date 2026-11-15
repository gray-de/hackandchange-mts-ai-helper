"""Пустышка-бэкенд для разработки интерфейса.

Нужна, чтобы страницу можно было открыть и прокликать до готовности
настоящего сервера. Заглушка повторяет адреса и поля из спецификации
(раздел 12) и держит данные в памяти: после перезапуска всё пропадает.

Запуск (без установки пакетов, только стандартная библиотека):

    python web/mock_server.py
    python web/mock_server.py --port 8000

Открыть: http://127.0.0.1:8000
"""
from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

STATIC_DIR = Path(__file__).resolve().parent / "static"
MIME = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
}

# ---------------------------------------------------------------- хранилище

_lock = threading.Lock()
_sessions: dict[str, dict] = {}
_leads: dict[str, dict] = {}

# История переживает перезапуск: иначе нельзя проверить, что страница
# восстанавливает диалог после F5. Настоящий бэкенд заменит это на SQLite.
STATE_DIR = Path(__file__).resolve().parent / ".state"
# Тесты поднимают свою копию с отдельным файлом: иначе проверки смешивались бы
# с историей, которую человек видит в браузере.
STATE_FILE = Path(os.environ["MOCK_STATE_FILE"]) if os.environ.get("MOCK_STATE_FILE") else STATE_DIR / "mock_state.json"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _new_id() -> str:
    return uuid.uuid4().hex[:12]


def _load_state() -> None:
    try:
        with STATE_FILE.open(encoding="utf-8") as f:
            data = json.load(f)
        _sessions.update(data.get("sessions") or {})
        _leads.update(data.get("leads") or {})
    except FileNotFoundError:
        pass
    except Exception:
        # Битый файл не должен мешать запуску — просто начинаем с пустого.
        pass


def _save_state() -> None:
    """Сохраняет состояние. Ошибка записи не критична для работы."""
    try:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = STATE_FILE.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump({"sessions": _sessions, "leads": _leads}, f,
                      ensure_ascii=False, indent=1)
        tmp.replace(STATE_FILE)
    except Exception:
        pass


# ---------------------------------------------------------------- заглушки

# Ответы подобраны так, чтобы за один диалог прошли все четыре режима.
SCENARIO = [
    {
        "match": r"счет|счёт|тариф|дорог|вырос|экономи|снизить",
        "mode": "CLARIFY",
        "text": (
            "Понял задачу. Чтобы подобрать решение, уточните: это одно помещение "
            "или несколько объектов? И какая у вас ценовая категория — первая или "
            "четвёртая?"
        ),
        "products": ["solar"],
        "missing": ["регион", "тип и площадь кровли", "профиль потребления"],
        "suggest_lead": False,
    },
    {
        "match": r"кровл|крыш|шифер|фасад|панел|солнечн|станц",
        "mode": "ANSWER",
        "text": (
            "Для кровли подойдёт сетевая солнечная станция: она вырабатывает "
            "электричество в дневные часы, когда потребление максимально. "
            "Ориентир по стоимости — около 70 рублей за ватт, точную смету "
            "считает специалист после осмотра. Станция окупается примерно за "
            "5–7 лет при вашем профиле потребления.\n\n"
            "Сколько примерно квадратных метров кровли вы готовы отдать под панели?"
        ),
        "products": ["solar"],
        "missing": [],
        "suggest_lead": True,
    },
    {
        "match": r"счетчик|счётчик|учет|учёт|показани|аскуэ|прибор",
        "mode": "ANSWER",
        "text": (
            "Для сбора показаний с приборов учёта подходит АСКУЭ: данные "
            "передаются автоматически, без обхода объектов. Ориентир по "
            "стоимости — от 25 000 рублей в год за прибор на платформе. "
            "Подключение занимает несколько недель.\n\n"
            "Сколько всего приборов учёта нужно охватить?"
        ),
        "products": ["askue"],
        "missing": [],
        "suggest_lead": True,
    },
    {
        "match": r"потер|хищен|украл|воруют",
        "mode": "ANSWER",
        "text": (
            "Потери ищут по разнице между отпущенной и оплаченной энергией, "
            "с последующим разбором по часам и точкам учёта. Это позволяет "
            "найти небаланс и участки с подозрительным потреблением.\n\n"
            "У вас есть почасовые данные по точкам учёта?"
        ),
        "products": ["losses"],
        "missing": [],
        "suggest_lead": True,
    },
    {
        "match": r"договор|юрист|ответственност|коммерческ|итогов\w* цен|точн\w* цен",
        "mode": "HANDOFF",
        "text": (
            "Этот вопрос решает специалист: условия договора и итоговую "
            "стоимость может обсуждать только он. Оставьте контакт — "
            "менеджер свяжется и ответит предметно."
        ),
        "products": [],
        "missing": [],
        "suggest_lead": True,
    },
    {
        "match": r"погод|анекдот|футбол|рецепт|стих",
        "mode": "ABSTAIN",
        "text": (
            "В базе знаний Energytool нет подтверждённой информации по этому "
            "вопросу. Я консультирую только по продуктам и задачам "
            "энергетики — если нужно, передам вопрос специалисту."
        ),
        "products": [],
        "missing": [],
        "suggest_lead": True,
    },
]

DEFAULT_REPLY = {
    "mode": "CLARIFY",
    "text": (
        "Расскажите чуть подробнее: какой у вас объект и что хочется "
        "изменить — снизить счета, наладить учёт или найти потери?"
    ),
    "products": [],
    "missing": ["тип организации", "задача"],
    "suggest_lead": False,
}

# Ответ на уточняющий вопрос. Пустышка не разбирает смысл реплики, поэтому
# опирается на ход диалога: если консультант только что спросил уточнение,
# следующая реплика человека считается ответом.
ANSWER_AFTER_CLARIFY = {
    "mode": "ANSWER",
    "text": (
        "Спасибо, этого достаточно. Для одного объекта с первой ценовой "
        "категорией имеет смысл смотреть на сетевую солнечную станцию: она "
        "вырабатывает электричество в дневные часы, когда потребление "
        "максимально. Ориентир по стоимости — около 70 рублей за ватт, "
        "точную смету считает специалист после осмотра. Окупаемость при "
        "вашем профиле — примерно 5–7 лет.\n\n"
        "Оставьте контакт — менеджер уточнит детали и посчитает смету."
    ),
    "products": ["solar"],
    "missing": [],
    "suggest_lead": True,
}

SOURCES = [
    {"doc": "23-solar.md", "path": "Солнечные электростанции › Сколько стоит",
     "line_start": 41, "line_end": 58, "score": 0.842, "used": True,
     "text": "Стоимость солнечной электростанции зависит от мощности и состава "
             "оборудования. Ориентир для частного дома — от 250 тысяч рублей за 3 кВт. "
             "В комплект входят панели, инвертор, крепления и кабель. Монтаж считается "
             "отдельно и зависит от типа кровли. Для промышленных объектов цена "
             "рассчитывается по проекту, потому что состав оборудования подбирается "
             "под профиль потребления и требования к резервированию мощности."},
    {"doc": "23-solar.md", "path": "Солнечные электростанции › Что это",
     "line_start": 8, "line_end": 22, "score": 0.771, "used": True,
     "text": "Солнечная электростанция — это комплект панелей, инвертора и креплений, "
             "который вырабатывает электричество из света."},
    {"doc": "00-map.md", "path": "Карта продуктов › Ориентиры цен",
     "line_start": 12, "line_end": 30, "score": 0.655, "used": False,
     "text": "Ориентиры цен по продуктам портфеля: солнечные станции, накопители, "
             "зарядные станции для электромобилей."},
    {"doc": "20-portfolio.md", "path": "Портфель решений › Как выбрать",
     "line_start": 5, "line_end": 18, "score": 0.512, "used": False,
     "text": "Выбор решения начинается с задачи клиента и профиля потребления."},
]

MODE_REASON = {
    "ANSWER": "ответ по фрагментам",
    "CLARIFY": "не хватает данных для рекомендации",
    "ABSTAIN": "нет подтверждённых фрагментов",
    "HANDOFF": "тема для специалиста",
}


def _pick(message: str):
    """Ищет сценарий по ключевым словам. None — значит, не угадали."""
    low = message.lower().replace("ё", "е")
    for case in SCENARIO:
        if re.search(case["match"], low):
            return case
    return None


def _follow_up(session: dict):
    """Ответ клиента на только что заданный уточняющий вопрос."""
    for m in reversed(session.get("messages") or []):
        if m.get("role") == "assistant":
            return ANSWER_AFTER_CLARIFY if m.get("mode") == "CLARIFY" else None
    return None


def _summary(company: str, phone: str, region: str = "", topic: str = "") -> str:
    """Резюме для менеджера: одно-два предложения, без полного диалога."""
    topic = topic or "снижение затрат на электроэнергию"
    where = [f"Компания «{company}»" if company else "", region]
    tail = ", ".join(p for p in where if p)
    phone_text = f"телефон {phone}"
    body = f"{tail}, {phone_text}" if tail else phone_text.capitalize()
    return f"Клиент обсуждал {topic}. {body}. Запрос передан менеджеру."


# ---------------------------------------------------------------- обработчики

def handle_session() -> tuple[int, dict]:
    sid = _new_id()
    with _lock:
        _sessions[sid] = {
            "id": sid,
            "created_at": _now(),
            "closed_at": None,
            "messages": [],
            "lead_id": None,
        }
        created = _sessions[sid]["created_at"]
        _save_state()
    return 201, {"session_id": sid, "created_at": created, "closed_at": None}


def handle_close(sid: str) -> tuple[int, dict]:
    """Закрыть диалог: он остаётся в архиве, писать в него больше нельзя."""
    with _lock:
        session = _sessions.get(sid)
        if session is None:
            return 404, {"detail": "Сессия не найдена"}
        if session.get("closed_at") is None:
            session["closed_at"] = _now()
            _save_state()
        return 200, {
            "session_id": session["id"],
            "created_at": session["created_at"],
            "closed_at": session["closed_at"],
        }


def handle_chat(sid: str, body: dict) -> tuple[int, dict]:
    message = (body.get("message") or "").strip()
    want_debug = bool(body.get("debug"))

    with _lock:
        session = _sessions.get(sid)
    if session is None:
        return 404, {"detail": "Сессия не найдена"}
    if not message:
        return 400, {"detail": "Пустое сообщение"}

    started = time.perf_counter()
    case = _pick(message) or _follow_up(session) or DEFAULT_REPLY
    time.sleep(0.35)  # имитация задержки модели

    retrieval_ms = 41 + (len(message) % 17)
    generation_ms = round((time.perf_counter() - started) * 1000) - retrieval_ms
    total_ms = round((time.perf_counter() - started) * 1000)

    with _lock:
        session["messages"].append(
            {"id": len(session["messages"]) + 1, "role": "user", "content": message,
             "mode": None, "latency_ms": None, "suggest_lead": False,
             "created_at": _now()}
        )
        session["messages"].append(
            {"id": len(session["messages"]) + 1, "role": "assistant",
             "content": case["text"], "mode": case["mode"], "latency_ms": total_ms,
             "suggest_lead": case.get("suggest_lead", False), "created_at": _now()}
        )
        message_id = session["messages"][-1]["id"]
        _save_state()

    payload = {
        "session_id": sid,
        "message_id": message_id,
        "text": case["text"],
        "mode": case["mode"],
        "suggest_lead": case.get("suggest_lead", False),
    }

    if want_debug:
        payload["debug"] = {
            "mode": case["mode"],
            "reason": MODE_REASON.get(case["mode"], "—"),
            "products": case.get("products", []),
            "missing_slots": case.get("missing", []),
            "index_mode": "FULL",
            "q_last": message,
            "q_ctx": message,
            "timings_ms": {"retrieval": retrieval_ms, "generation": generation_ms},
            "total_ms": total_ms,
            "sources": SOURCES if case.get("products") else SOURCES[2:],
        }
    return 201, payload


def handle_sessions() -> tuple[int, list]:
    with _lock:
        items = sorted(_sessions.values(), key=lambda s: s["created_at"], reverse=True)
        out = []
        for s in items:
            out.append({
                "session_id": s["id"],
                "created_at": s["created_at"],
                "closed_at": s.get("closed_at"),
                "message_count": len(s["messages"]),
                "lead_id": s.get("lead_id"),
            })
    return 200, out


def handle_session_detail(sid: str) -> tuple[int, dict]:
    with _lock:
        session = _sessions.get(sid)
        if session is None:
            return 404, {"detail": "Сессия не найдена"}
        lead = _leads.get(session.get("lead_id")) if session.get("lead_id") else None
        return 200, {
            "session_id": session["id"],
            "created_at": session["created_at"],
            "closed_at": session.get("closed_at"),
            "lead": lead,
            "messages": [dict(m) for m in session["messages"]],
        }


def handle_lead(body: dict) -> tuple[int, dict]:
    sid = body.get("session_id") or ""
    phone = (body.get("phone") or "").strip()
    if len(re.sub(r"\D", "", phone)) < 10:
        return 400, {"detail": "Телефон указан не полностью"}

    lead_id = _new_id()
    with _lock:
        session = _sessions.get(sid) or {}
        messages = session.get("messages") or []
        topic = ""
        for m in reversed(messages):
            if m["role"] == "user":
                topic = m["content"][:80]
                break

    summary = _summary(
        (body.get("company") or "").strip(),
        phone,
        (body.get("region") or "").strip(),
        topic,
    )
    with _lock:
        _leads[lead_id] = {
            "id": lead_id, "session_id": sid, "phone": phone,
            "name": body.get("name"), "company": body.get("company"),
            "region": body.get("region"),
            "summary": summary, "created_at": _now(),
        }
        if sid in _sessions:
            _sessions[sid]["lead_id"] = lead_id
        _save_state()
    return 201, {"lead_id": lead_id, "summary": summary}


# ---------------------------------------------------------------- HTTP

class Handler(BaseHTTPRequestHandler):
    server_version = "EnergytoolMock/1.0"

    def log_message(self, fmt, *args):  # тише в консоли
        return

    # --- helpers ---
    def _json(self, status: int, payload) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _file(self, path: Path) -> None:
        if not path.is_file():
            self.send_error(404, "Not found")
            return
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", MIME.get(path.suffix, "application/octet-stream"))
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if not length:
            return {}
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return {}

    # --- routes ---
    def do_GET(self):  # noqa: N802
        path = urlparse(self.path).path
        if path == "/api/sessions":
            return self._json(*handle_sessions())
        if path == "/api/leads":
            with _lock:
                return self._json(200, list(_leads.values()))
        if path.startswith("/api/sessions/"):
            return self._json(*handle_session_detail(unquote(path.split("/")[-1])))
        if path in ("/", "/index.html"):
            return self._file(STATIC_DIR / "index.html")
        candidate = (STATIC_DIR / path.lstrip("/")).resolve()
        if STATIC_DIR.resolve() in candidate.parents:
            return self._file(candidate)
        self.send_error(404, "Not found")

    def do_POST(self):  # noqa: N802
        path = urlparse(self.path).path
        body = self._body()

        if path == "/api/sessions":
            return self._json(*handle_session())
        if path == "/api/leads":
            return self._json(*handle_lead(body))
        if path.startswith("/api/sessions/") and path.endswith("/messages"):
            sid = unquote(path[len("/api/sessions/"):-len("/messages")])
            return self._json(*handle_chat(sid, body))

        self.send_error(404, "Not found")

    def do_PATCH(self):  # noqa: N802
        path = urlparse(self.path).path
        self._body()  # дочитать тело, иначе соединение повиснет

        if path.startswith("/api/sessions/"):
            return self._json(*handle_close(unquote(path[len("/api/sessions/"):])))

        self.send_error(404, "Not found")


def main() -> int:
    parser = argparse.ArgumentParser(description="Пустышка-бэкенд Energytool")
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    args = parser.parse_args()

    _load_state()
    if _sessions:
        print(f"История восстановлена: {len(_sessions)} диалогов, {len(_leads)} заявок")

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Чат: http://{args.host}:{args.port}")
    print("Остановить: Ctrl+C")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nОстановлено.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
