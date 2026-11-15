# Energytool AI-консультант: API чата

Веб-часть для ядра консультанта (`rag_core/`, написано AI-инженером по спецификации v0.1):
диалоги и история, режим отладки, заявки менеджеру с резюме. Ядро подключается без изменений.

## Как это устроено

```
браузер ──► FastAPI (app/) ──► rag_core.Engine.reply(messages)   (в пуле потоков)
                │                    │
                │                    └─ поиск по базе знаний, режим, LLM, проверка ответа
                └─► PostgreSQL: sessions, messages, leads (+ data/leads.txt)
```

- `rag_core/` это папка из `energytool-submission.zip`, файлы не правим. Обновление ядра: заменить файлы в папке.
- Ядро **блокирующее**, поэтому API вызывает его в пуле потоков (`ENGINE_WORKERS`, по умолчанию 4).
- База знаний и индекс грузятся **в фоне при старте**. Пока идёт загрузка, `/health` отвечает
  (`"engine": "loading"`), а отправка сообщения возвращает 503.
- Заявка создаётся формой `POST /api/leads` (обязателен только телефон). Когда её предлагать,
  решает ядро и сообщает флагом `suggest_lead` в ответе чата.
- Резюме заявки составляет отдельный вызов LLM (`app/services/summary.py`). Если LLM недоступна,
  резюме строится без модели, и заявка всё равно создаётся.

## Запуск

База знаний: положите `knowledge-base.zip` в папку `kb/` (в Git она не попадает, публиковать её нельзя).

```bash
cp .env.example .env     # задайте пароль БД и LLM_BASE_URL, LLM_API_KEY, LLM_MODEL
docker compose up --build        # API: http://localhost:8000, Swagger: /docs
```

Поднимаются `db` (PostgreSQL 16) и `api`. API сам применяет миграции и запускает сервер.
Кэш эмбеддингов лежит в томе `ragcache`, поэтому повторные запуски быстрее.

Без Docker для API (БД всё равно в контейнере):

```bash
docker compose up -d db
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
alembic upgrade head
uvicorn app.main:app --reload
pytest                     # тесты на SQLite, ни PostgreSQL, ни ключи не нужны
```

## Эндпоинты

Ресурсы: диалоги (`sessions`), сообщения диалога (`messages`), заявки (`leads`).

| Метод | Путь | Что делает |
|---|---|---|
| POST | `/api/sessions` | Начать диалог, новый `session_id` |
| GET | `/api/sessions` | История всех диалогов, в том числе без заявки |
| GET | `/api/sessions/{id}` | Реплики диалога и заявка. Отладка только с `?debug=true` |
| PATCH | `/api/sessions/{id}` | Закрыть диалог: `{"closed": true}` |
| POST | `/api/sessions/{id}/messages` | Сообщение клиента, в ответе реплика консультанта |
| POST | `/api/leads` | Заявка: `session_id`, `phone` обязательны; `name`, `company` по желанию |
| GET | `/api/leads`, `/api/leads/{id}` | Заявки для менеджера |
| GET | `/health` | `{"status": "ok", "engine": "loading" / "ready" / "failed"}` |

**«Новый диалог»** это два запроса: `PATCH /api/sessions/{старый id}` с `{"closed": true}`
(диалог остаётся в архиве) и `POST /api/sessions` (новый пустой диалог).

Заголовок `X-Process-Time-ms` приходит в каждом ответе.

### Пример сообщения

```http
POST /api/sessions/6f1c.../messages
{"message": "У нас завод, хотим считать электроэнергию по цехам", "debug": true}
```
```json
201 Created
{
  "session_id": "6f1c...",
  "message_id": 2,
  "text": "Для учёта по цехам подойдёт АСКУЭ. Сколько у вас приборов?",
  "mode": "ANSWER",
  "suggest_lead": false,
  "debug": {
    "mode": "ANSWER",
    "products": ["askue"],
    "latency_ms": 2410.3,
    "timings_ms": {"retrieval": 310.2, "generation": 2050.8, "total": 2400.1},
    "tokens": {"prompt": 1850, "completion": 64},
    "q_last": "У нас завод, хотим считать электроэнергию по цехам",
    "q_ctx": "У нас завод, хотим считать электроэнергию по цехам",
    "reason": "ответ по фрагментам",
    "missing_slots": [],
    "sources": [{"chunk_id": "22-askue.md:9:1", "doc": "22-askue.md", "path": ["АСКУЭ", "Частые вопросы"],
                 "line_start": 9, "line_end": 12, "score": 0.83, "used": true}],
    "sources_text": ["22-askue.md › АСКУЭ › Частые вопросы: 0.83 [использован]"],
    "engine": {"guard": [], "dense_used": true, "index_mode": "FULL"}
  }
}
```

### Пример заявки

```http
POST /api/leads
{"session_id": "6f1c...", "phone": "8 999 123-45-67", "name": "Иван Иванов", "company": "Ромашка"}
```
```json
201 Created
{"lead_id": 1, "summary": "Клиент хочет учитывать электроэнергию по цехам завода. Около 40 приборов."}
```
Телефон сохраняется как `+79991234567`.

`mode`: `ANSWER`, `CLARIFY`, `ABSTAIN`, `HANDOFF`, а также `ERROR`: ядро вернуло запасной текст из-за сбоя LLM.
Имена файлов и источники видны **только** в `debug` (требование R8).

Коды ошибок: `404` нет такой сессии или заявки, `409` диалог закрыт или заявка уже создана,
`422` неверный запрос (пустое или длиннее 2000 символов сообщение, неверный телефон),
`502` сбой ядра, `503` ядро ещё грузится или не загрузилось, `504` ядро не ответило за `ENGINE_TIMEOUT_S`.
При 502 и 504 сообщение не сохраняется, запрос можно повторить.

## Миграции (Alembic)

```bash
alembic upgrade head                                    # применить
alembic revision --autogenerate -m "описание"           # после правки app/db.py
alembic check                                           # модели и БД совпадают?
```

Миграции `0001` и `0002` написаны вручную, после первого запуска выполните `alembic check`.
Миграция `0002` удаляет колонку `sessions.lead_fields` (поля заявки теперь вводит форма).

## Настройки

Настройки веб-части (`DATABASE_URL`, `KB_PATH`, `ENGINE_WORKERS`, `ENGINE_TIMEOUT_S`,
`MAX_HISTORY_MESSAGES`, `LEADS_TXT_PATH`) читает `app/config.py`. Настройки ядра (`LLM_*`, `EMB_MODEL`,
`USE_DENSE`, `T_LOW` и остальные) читает `rag_core/config.py` из переменных окружения; вне Docker
значения берутся из `.env` (реальные переменные окружения сильнее). См. `.env.example`.

## Ограничения

- **Не проверено на настоящих базе знаний и LLM.** Адаптер сверен с реальным ядром на крошечной
  базе с поддельной LLM; `pytest`, `docker compose`, PostgreSQL и пути `bm25s` и `httpx` не запускались.
- Таймаут `ENGINE_TIMEOUT_S` отдаёт 504 клиенту, но поток ядра при этом дорабатывает запрос до конца
  (у ядра свои таймауты и повторы, худший случай дольше 60 секунд).
- Нет авторизации: `GET /api/sessions` и `/api/leads` открыты всем, `session_id` защищён только тем, что
  это случайный UUID. Для прототипа допустимо, для продакшена нужен токен администратора.
- Нет rate limit на сессию и стриминга ответа.
- Блокировки диалогов и загруженное ядро живут в памяти процесса, поэтому запускается один воркер uvicorn.
- Базу знаний, индексы, кэш эмбеддингов и (при необходимости) `rag_core/blocklist.txt` не публикуйте
  в открытом репозитории.
