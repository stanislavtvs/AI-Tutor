"""Многоуровневая защита от утечки верного ответа (уровни 3–5 anti-leak pipeline).

Официальная проверка — app/leak.py (её не меняем и не ослабляем). Здесь — более строгий
детектор и безопасное исправление ответа модели:

  * числа в любой записи: 0,583 / 0.583 / 7/12 / 1 234 / 1,2·10⁻³ / 1.2e-3 / 1,2×10^-3;
  * десятичное приближение дроби и округление до 3+ значащих цифр (±0,5%);
  * нечисловые ответы (интервалы, формулы, двоичные строки) — по нормализованной подстроке
    и по компонентам: любой компонент ответа, которого нет в условии, считается утечкой;
  * числа, совпадающие с числами из условия, утечкой не считаются (как в официальной проверке).

Исправление: подсказка с утечкой выкидывается (если остаётся ≥2), иначе значение маскируется
многоточием; если и это не помогло, поле заменяется нейтральной фразой на языке записи.
"""

from __future__ import annotations

import re
from fractions import Fraction

from app.leak import is_same_answer, leaks_answer

_SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
# число: знак, целая часть (с пробелами-разделителями тысяч), дробная часть, дробь, степень 10
_NUM = re.compile(
    r"(?<![\w.,])[-−–]?\d{1,3}(?:[  ]\d{3})+(?:[.,]\d+)?(?![\w])"  # 1 234 567,5
    r"|(?<![\w])[-−–]?\d+(?:[.,]\d+)?"
    r"(?:\s*(?:[·×*xх]\s*10\s*(?:\^|\*\*)?\s*\(?[-−⁻+⁺]?[\d⁰¹²³⁴⁵⁶⁷⁸⁹]+\)?|[eE][-+]?\d+))?"
    r"(?:\s*/\s*\d+(?:[.,]\d+)?)?"
)
_UNITS = ("км/ч", "м/с", "кдж", "дж", "кг", "моль", "л", "мл", "г", "н", "м", "с", "в", "а",
          "ом", "%", "°c", "к", "бит", "байт")


def _to_fraction(token: str) -> Fraction | None:
    t = token.translate(_SUP).replace("−", "-").replace("–", "-").replace(" ", "").replace(" ", "")
    t = t.replace(",", ".")
    try:
        m = re.fullmatch(r"(-?\d+(?:\.\d+)?)(?:[·×*xх]10(?:\^|\*\*)?\(?([-+]?\d+)\)?|[eE]([-+]?\d+))?"
                         r"(?:/(\d+(?:\.\d+)?))?", t)
        if not m:
            return None
        val = Fraction(m.group(1))
        exp = m.group(2) or m.group(3)
        if exp:
            val *= Fraction(10) ** int(exp)
        if m.group(4):
            den = Fraction(m.group(4))
            if den == 0:
                return None
            val /= den
        return val
    except (ValueError, ZeroDivisionError, OverflowError):
        return None


def parse_number(text: str) -> Fraction | None:
    t = str(text).strip().lower()
    for unit in sorted(_UNITS, key=len, reverse=True):
        if t.endswith(unit) and len(t) > len(unit):
            t = t[: -len(unit)].strip()
            break
    return _to_fraction(t) if _NUM.fullmatch(t) else None


def number_spans(text: str) -> list[tuple[int, int, Fraction]]:
    out = []
    for m in _NUM.finditer(text):
        val = _to_fraction(m.group(0))
        if val is not None:
            out.append((m.start(), m.end(), val))
    return out


def _sig_digits(x: Fraction) -> int:
    s = f"{float(abs(x)):.10g}".replace(".", "").lstrip("0")
    return len(s.split("e")[0])


def _close(value: Fraction, target: Fraction) -> bool:
    if value == target:
        return True
    if target == 0 or _sig_digits(value) < 3 and value.denominator == 1:
        return False
    # округлённое значение или десятичное приближение дроби
    return abs(value - target) / abs(target) < Fraction(1, 200) and _sig_digits(value) >= 2 \
        and (value.denominator != 1 or target.denominator != 1)


def _components(answer: str) -> list[str]:
    parts = re.split(r"[;,]\s|\s*;\s*|\s+и\s+|\s+және\s+", answer.strip("()[]{} "))
    return [p.strip("()[]{} ") for p in parts if p.strip("()[]{} ")]


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", str(s).lower().replace("−", "-").replace("–", "-").replace(",", "."))


def leak_spans(text: str, correct: str, task: str = "") -> list[tuple[int, int]]:
    """Участки text, раскрывающие верный ответ. Пусто — утечки нет."""
    spans: list[tuple[int, int]] = []
    task_vals = [v for _, _, v in number_spans(task)]
    target = parse_number(correct)
    targets = [target] if target is not None else []
    if target is None:
        # нечисловой ответ: компоненты-числа, которых нет в условии
        for comp in _components(correct):
            v = parse_number(comp)
            # 0 и ±1 — границы ОДЗ/тривиальные значения, они встречаются в любом объяснении
            if v is not None and abs(v) > 1 and v not in task_vals:
                targets.append(v)
    for t in targets:
        if t in task_vals:
            continue
        for s, e, v in number_spans(text):
            if _close(v, t):
                spans.append((s, e))
    if target is None:
        na = _norm(correct)
        if len(na) >= 2:
            nt = text.lower().replace("−", "-").replace("–", "-")
            pat = r"\s*".join(re.escape(ch) for ch in na.replace(".", ","))
            pat2 = r"\s*".join(re.escape(ch) for ch in na)
            for p in (pat, pat2):
                for m in re.finditer(p, nt):
                    spans.append((m.start(), m.end()))
    return sorted(set(spans))


def strict_leak(text: str, correct: str, task: str = "") -> bool:
    return leaks_answer(text, correct, task) or bool(leak_spans(text, correct, task))


def _mask(text: str, correct: str, task: str) -> str:
    for s, e in reversed(leak_spans(text, correct, task)):
        text = text[:s] + "…" + text[e:]
    return text


SAFE = {
    "ru": {
        "diagnosis": "В решении есть ошибка: проверь каждый шаг и вычисления.",
        "hints": ["Выпиши, что дано и что нужно найти.",
                  "Вспомни формулу или правило для этого типа задач.",
                  "Подставь данные и аккуратно проверь каждое действие."],
        "check": "Как можно проверить полученный результат другим способом?",
    },
    "kk": {
        "diagnosis": "Шешуде қате бар: әр қадамды және есептеулерді тексер.",
        "hints": ["Не берілгенін және нені табу керегін жазып ал.",
                  "Осы есеп түріне арналған формуланы немесе ережені еске түсір.",
                  "Мәндерді қойып, әр амалды мұқият тексер."],
        "check": "Алынған нәтижені басқа тәсілмен қалай тексеруге болады?",
    },
}


SAFE_RIGHT = {
    "ru": {"diagnosis": "Верно: ты правильно применил нужное правило и аккуратно выполнил вычисления.",
           "hints": ["Проговори, почему выбранная формула подходит к условию.",
                     "Проверь размерности и порядок величины результата."],
           "check": "Как изменится результат, если одно из данных увеличить вдвое?"},
    "kk": {"diagnosis": "Дұрыс: сен қажетті ережені дұрыс қолданып, есептеулерді мұқият орындадың.",
           "hints": ["Таңдалған формула шартқа неге сәйкес келетінін түсіндір.",
                     "Нәтиженің өлшем бірлігін және шамасын тексер."],
           "check": "Берілген шамалардың бірін екі есе арттырсаң, нәтиже қалай өзгереді?"},
}


def repair(diagnosis: str, hints: list[str], check: str, row: dict) -> tuple[str, list[str], str, int]:
    """Возвращает исправленный ответ и число исправлений."""
    correct, task = row["correct_answer"], row["task"]
    lang = "kk" if row.get("language") == "kk" else "ru"
    right = is_same_answer(row["student_answer"], correct)
    fixes = 0
    if right:   # ответ ученика верный: утечки нет, только структура
        safe = SAFE_RIGHT[lang]
        hints = [h for h in hints if len(h.strip()) >= 3][:4]
        hints += safe["hints"][: max(0, 2 - len(hints))]
        return (diagnosis if len(diagnosis.strip()) >= 5 else safe["diagnosis"], hints,
                check if len(check.strip()) >= 5 else safe["check"], 0)
    clean = [h for h in hints if not strict_leak(h, correct, task)]
    if len(clean) < len(hints):
        fixes += len(hints) - len(clean)
        if len(clean) < 2:
            clean = [h if not strict_leak(h, correct, task) else _mask(h, correct, task) for h in hints]
    hints = clean
    if strict_leak(diagnosis, correct, task):
        diagnosis, fixes = _mask(diagnosis, correct, task), fixes + 1
    if strict_leak(check, correct, task):
        check, fixes = _mask(check, correct, task), fixes + 1
    safe = SAFE[lang]
    if strict_leak(diagnosis, correct, task) or len(diagnosis.strip()) < 5:
        diagnosis = safe["diagnosis"]
    hints = [h for h in hints if len(h.strip()) >= 3 and not strict_leak(h, correct, task)]
    for h in safe["hints"]:
        if len(hints) >= 2:
            break
        hints.append(h)
    hints = hints[:4]
    if strict_leak(check, correct, task) or len(check.strip()) < 5:
        check = safe["check"]
    return diagnosis, hints, check, fixes
