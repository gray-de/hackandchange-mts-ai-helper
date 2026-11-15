"""Резюме диалога для менеджера (спецификация, раздел 12).

В ядре этой функции нет, поэтому она живёт в веб-части и использует
тот же клиент LLM (engine.llm). Если LLM недоступна, строится простое резюме
без модели, чтобы заявка всё равно создалась.
"""
import logging

log = logging.getLogger(__name__)

SUMMARY_SYSTEM = (
    "Ты помощник отдела продаж МТС Energytool. По диалогу клиента с консультантом напиши "
    "резюме для менеджера: 1-2 предложения по-русски. Укажи потребность клиента, ключевые "
    "параметры (объект, мощность, регион и т.п., если названы), обсуждавшиеся продукты и "
    "ограничения. Общие вопросы об энергетике не включай. Ничего не выдумывай: только то, "
    "что есть в диалоге. Без вступлений, списков и обращения к менеджеру."
)
MAX_MESSAGES = 6
MAX_MESSAGE_CHARS = 300
MAX_DIALOG_CHARS = 1500
MAX_SUMMARY_CHARS = 800


def dialog_text(history: list) -> str:
    lines = []
    for m in history[-MAX_MESSAGES:]:
        speaker = "Клиент" if m.role == "user" else "Ассистент"
        lines.append(f"{speaker}: {m.content[:MAX_MESSAGE_CHARS]}")
    return "\n".join(lines)[-MAX_DIALOG_CHARS:]


def fallback_summary(history: list, products: list[str]) -> str:
    """Резюме без модели: что спрашивал клиент и какие продукты обсуждались."""
    asks = [m.content.strip() for m in history if m.role ==
            "user" and m.content.strip()]
    first = asks[0][:300] if asks else "обращение без текста"
    text = f"Клиент написал: «{first}»."
    if products:
        text += f" Обсуждались продукты (теги): {', '.join(products)}."
    return text


def make_summary(llm, history: list, products: list[str]) -> str:
    """Блокирующая функция: вызывается в потоке. Никогда не бросает исключений."""
    if llm is None:
        return fallback_summary(history, products)
    messages = [
        {"role": "system", "content": SUMMARY_SYSTEM},
        {"role": "user",
            "content": f"ДИАЛОГ:\n{dialog_text(history)}\n\nРезюме для менеджера:"},
    ]
    try:
        text, _ = llm.chat(messages, 2000, 0.1)
    except Exception:
        log.exception(
            "Не удалось составить резюме с помощью LLM, беру простое")
        text = ""
    text = " ".join((text or "").split())[:MAX_SUMMARY_CHARS]
    return text or fallback_summary(history, products)
