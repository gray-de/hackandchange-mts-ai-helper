"""Выбор режима ответа (спецификация, раздел 7). Без дополнительного вызова LLM.

Порядок проверок важен: первое совпадение выигрывает.
  1. HANDOFF  - вопрос вне компетенции бота (договор, итоговая цена, настройка приборов...)
  2. ABSTAIN  - во фрагментах ничего нет или реранкер очень уверен, что ответа нет (порог T_low)
  3. CLARIFY  - не хватает двух и более слотов, а клиент просит рекомендацию
  4. ANSWER   - всё остальное
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import glossary

HANDOFF_RE = re.compile(
    r"юрист|юридическ|заключени\w* по закон|договор|ответственност|"
    r"коммерческ\w* предложени|итогов\w* (цен|стоимост|сумм)|"
    r"точн\w* (цен|стоимост|сумм)|техническ\w* документац|настро\w* прибор|"
    r"обязательств|от имени компании|гарантирую срок|сроки монтажа"
)
DECISION_RE = re.compile(
    r"стоит ли|стоит вообще|подойд|имеет смысл|имеет ли|выгод|с чего|что выбрать|"
    r"можно ли поставить|нужно ли|надо ли|подскажите|посоветуйте"
)
LEAD_REQUEST_RE = re.compile(
    r"свяж|перезвон|позвон|звонок|расч[её]т|оценк|предварительн|коммерческ"
)
LEAD_REFUSAL_RE = re.compile(
    r"не готов|не хочу|не буду|без телефон|не оставл\w* (телефон|контакт|номер)|пока не готов"
)


@dataclass
class Decision:
    mode: str                  # ANSWER | CLARIFY | ABSTAIN | HANDOFF
    reason: str
    missing_slots: list[str]


def decide(last_user: str, user_text: str, products: list[str], has_domain_fragments: bool,
           fragments_count: int, max_rerank: float | None, t_low: float | None) -> Decision:
    text = glossary.norm(last_user)

    # 1. HANDOFF: вопрос вне карты продуктов или явно про специалиста
    if HANDOFF_RE.search(text):
        return Decision("HANDOFF", "тема для специалиста", [])
    if not products and not has_domain_fragments:
        return Decision("HANDOFF", "направление вне карты продуктов", [])

    # 2. ABSTAIN: нет фрагментов или реранкер уверенно говорит «нет»
    if fragments_count == 0:
        return Decision("ABSTAIN", "нет фрагментов", [])
    if t_low is not None and max_rerank is not None and max_rerank < t_low:
        return Decision("ABSTAIN", f"реранкер ниже порога {t_low}", [])

    # 3. CLARIFY: не хватает нескольких слотов, и клиент просит рекомендацию
    if products:
        missing = glossary.missing_slots(products[0], user_text)
        if len(missing) >= 2 and DECISION_RE.search(text):
            return Decision("CLARIFY", "не хватает данных для рекомендации", missing)

    # 4. ANSWER
    return Decision("ANSWER", "ответ по фрагментам", [])


def suggest_lead(messages, mode: str, products: list[str], last_user: str) -> bool:
    """Нужно ли предложить оставить контакт (код решает, не модель).

    Отказ клиента («пока не готов оставлять телефон») подавляет предложения
    на всю сессию: проверяем все реплики клиента.
    """
    user_msgs = [m.content for m in messages if m.role == "user"]
    if any(LEAD_REFUSAL_RE.search(glossary.norm(t)) for t in user_msgs):
        return False
    if mode in ("ABSTAIN", "HANDOFF"):
        return True
    if LEAD_REQUEST_RE.search(glossary.norm(last_user)):
        return True
    concrete_task = len(glossary.norm(" ".join(user_msgs))) > 120
    return mode == "ANSWER" and bool(products) and concrete_task
