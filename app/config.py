from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Настройки веб-части (API, БД, запуск консультанта).

    Настройки самого консультанта (LLM_BASE_URL, LLM_API_KEY, LLM_MODEL, EMB_MODEL,
    USE_DENSE, T_LOW и т.д.) читает ядро rag_core из переменных окружения,
    см. rag_core/config.py и .env.example.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- API и БД ---
    database_url: str = "postgresql+asyncpg://energybot:energybot@localhost:5432/energybot"
    # Создавать таблицы через create_all. В проде схему ведёт Alembic, поэтому False;
    # включается только в тестах (SQLite).
    auto_create_tables: bool = False
    # В .env списком JSON: CORS_ORIGINS=["http://localhost:5173"]
    cors_origins: list[str] = ["*"]

    # --- Консультант ---
    kb_path: str = "kb/knowledge-base.zip"
    # Сколько ответов консультанта считается одновременно (остальные ждут в очереди)
    engine_workers: int = Field(default=4, ge=1, le=8)
    # Сколько ждём ответ консультанта, секунды (у ядра свои таймауты httpx и повторы)
    engine_timeout_s: float = Field(default=180.0, gt=0)
    # Сколько последних реплик видит консультант (спецификация: для веба 12)
    max_history_messages: int = Field(default=12, ge=1)
    # Сколько ждём LLM при составлении резюме заявки, секунды
    summary_timeout_s: float = Field(default=300.0, gt=0)

    # Человекочитаемый список заявок (спецификация, раздел 12). Пусто = не писать.
    leads_txt_path: str = "data/leads.txt"


@lru_cache
def get_settings() -> Settings:
    return Settings()
