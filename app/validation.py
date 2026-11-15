import re


def normalize_phone(raw: str) -> str | None:
    """Приводит российский номер к виду +7XXXXXXXXXX или возвращает None.

    Принимает: +7 (999) 123-45-67, 8 999 123 45 67, 9991234567.
    Эту же функцию стоит использовать внутри консультанта при разборе реплик.
    """
    digits = re.sub(r"\D", "", raw)
    if len(digits) == 11 and digits[0] in "78":
        digits = digits[1:]
    if len(digits) != 10 or digits[0] in "01":
        return None
    return f"+7{digits}"
