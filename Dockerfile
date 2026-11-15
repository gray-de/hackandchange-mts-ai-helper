FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /srv

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY rag_core ./rag_core
COPY web/static ./web/static
COPY migrations ./migrations
COPY alembic.ini .

EXPOSE 8000

# /health отвечает, пока ядро грузит базу знаний, поэтому проверка не падает на старте
HEALTHCHECK --interval=10s --timeout=3s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

# Сначала миграции, потом сервер.
# Один воркер: блокировки диалогов и загруженное ядро живут в памяти процесса.
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn app.main:app --host 0.0.0.0 --port 8000"]
