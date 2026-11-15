"""Подключение ядра консультанта (папка rag_core).

Ядро написано как набор плоских модулей с абсолютными импортами
(`from config import Config`), потому что solution.py на платформе запускается
как скрипт из корня ZIP. Поэтому мы не превращаем rag_core в пакет, а добавляем
папку в sys.path. Файлы ядра не меняем: обновление от AI-инженера это просто
замена файлов в rag_core/.
"""
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

from app.config import Settings

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
RAG_DIR = ROOT / "rag_core"

if str(RAG_DIR) not in sys.path:
    sys.path.insert(0, str(RAG_DIR))


def make_message(role: str, content: str):
    """Реплика в формате ядра (dialog.Message). Модуль лёгкий, без тяжёлых зависимостей."""
    from dialog import Message

    return Message(role, content)


def build_rag_engine(settings: Settings):
    """Создаёт и загружает ядро: читает базу знаний и строит индекс.

    Вызывается в отдельном потоке при старте приложения (может занять время,
    если нужно посчитать эмбеддинги). Тяжёлые импорты делаем здесь, чтобы
    тесты (с подставным консультантом) не требовали numpy и scikit-learn.
    """
    # Ядро читает настройки только из переменных окружения, а не из .env.
    # Реальные переменные окружения сильнее .env (override=False).
    load_dotenv(ROOT / ".env", override=False)

    from config import Config
    from engine import Engine
    from llm import LLMClient

    cfg = Config.from_env()
    cfg.max_history = settings.max_history_messages
    if not (cfg.llm_base_url and cfg.llm_api_key and cfg.llm_model):
        log.warning(
            "LLM_BASE_URL, LLM_API_KEY или LLM_MODEL не заданы: поиск будет лексическим, "
            "а на вопросы консультант станет отвечать запасным текстом"
        )

    kb = Path(settings.kb_path)
    if not kb.is_file():
        raise FileNotFoundError(f"База знаний не найдена: {kb} (задайте KB_PATH)")

    engine = Engine(cfg, LLMClient(cfg))
    engine.load(str(kb))
    return engine
