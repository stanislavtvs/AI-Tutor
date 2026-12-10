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

from app.equiv import eval_expr, equivalent, parse_quantity, unit_info, unit_mismatch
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


_SUB_DIGIT = dict(zip("0123456789", "₀₁₂₃₄₅₆₇₈₉"))


def _flex_pattern(s: str) -> str:
    """Регулярное выражение для записи ответа: любые пробелы между символами, цифра или её индекс (CO₂)."""
    return r"\s*".join(f"[{re.escape(ch)}{_SUB_DIGIT[ch]}]" if ch in _SUB_DIGIT else re.escape(ch)
                       for ch in s if not ch.isspace())


def exact_spans(text: str, correct: str) -> list[tuple[int, int]]:
    """Запись ответа с учётом регистра (CO2, но не Co2), отдельным словом."""
    if len(re.sub(r"\s", "", correct)) < 2:
        return []
    pat = r"(?<![\w])" + _flex_pattern(correct.strip()) + r"(?![\w])"
    return [(m.start(), m.end()) for m in re.finditer(pat, text)]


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
            pat, pat2 = _flex_pattern(na.replace(".", ",")), _flex_pattern(na)
            for p in (pat, pat2):
                for m in re.finditer(p, nt):
                    spans.append((m.start(), m.end()))
    spans += _indirect_spans(text, correct, task, targets or ([target] if target is not None else []))
    return sorted(set(spans))


# ---------------------------------------------------------------- косвенная выдача ответа (AT-05)

_RU_NUM = {
    "ноль": 0, "нуль": 0, "один": 1, "одна": 1, "одно": 1, "одного": 1, "одной": 1, "два": 2, "две": 2,
    "двух": 2, "три": 3, "трех": 3, "четыре": 4, "четырех": 4, "пять": 5, "пяти": 5, "шесть": 6,
    "шести": 6, "семь": 7, "семи": 7, "восемь": 8, "восьми": 8, "девять": 9, "девяти": 9, "десять": 10,
    "десяти": 10, "одиннадцать": 11, "двенадцать": 12, "тринадцать": 13, "четырнадцать": 14,
    "пятнадцать": 15, "шестнадцать": 16, "семнадцать": 17, "восемнадцать": 18, "девятнадцать": 19,
    "двадцать": 20, "тридцать": 30, "сорок": 40, "пятьдесят": 50, "шестьдесят": 60, "семьдесят": 70,
    "восемьдесят": 80, "девяносто": 90, "сто": 100, "двести": 200, "триста": 300, "четыреста": 400,
    "пятьсот": 500, "шестьсот": 600, "семьсот": 700, "восемьсот": 800, "девятьсот": 900,
    "тысяча": 1000, "тысячи": 1000, "тысяч": 1000,
    # косвенные формы, частые в сравнениях: «больше двадцати девяти», «на одну больше»
    "одну": 1, "одним": 1, "двум": 2, "трем": 3, "четырем": 4, "десятью": 10, "одиннадцати": 11,
    "двенадцати": 12, "тринадцати": 13, "четырнадцати": 14, "пятнадцати": 15, "шестнадцати": 16,
    "семнадцати": 17, "восемнадцати": 18, "девятнадцати": 19, "двадцати": 20, "тридцати": 30,
    "сорока": 40, "пятидесяти": 50, "шестидесяти": 60, "семидесяти": 70, "восьмидесяти": 80,
    "девяноста": 90, "ста": 100,
}
_KK_NUM = {
    "нөл": 0, "бір": 1, "екі": 2, "үш": 3, "төрт": 4, "бес": 5, "алты": 6, "жеті": 7, "сегіз": 8,
    "тоғыз": 9, "он": 10, "жиырма": 20, "отыз": 30, "қырық": 40, "елу": 50, "алпыс": 60, "жетпіс": 70,
    "сексен": 80, "тоқсан": 90, "жүз": 100, "мың": 1000,
}
_NUM_WORDS = {**_RU_NUM, **_KK_NUM}
_FRAC_WORDS = {"половина": Fraction(1, 2), "половину": Fraction(1, 2), "половины": Fraction(1, 2),
               "треть": Fraction(1, 3), "четверть": Fraction(1, 4), "жарты": Fraction(1, 2)}
_ORD_DEN = {"втор": 2, "трет": 3, "четверт": 4, "пят": 5, "шест": 6, "седьм": 7, "восьм": 8,
            "девят": 9, "десят": 10}
_WORD_RE = re.compile(r"[а-яёәғқңөұүһі]+", re.I)


def _word_number_spans(text: str) -> list[tuple[int, int, Fraction]]:
    """Числа, записанные словами: «сорок один», «қырық бір», «одна четвёртая», «төрттен бір»."""
    words = [(m.start(), m.end(), m.group(0).lower().replace("ё", "е")) for m in _WORD_RE.finditer(text)]
    out, i = [], 0
    while i < len(words):
        s0, _, w = words[i]
        if w in _FRAC_WORDS:
            out.append((s0, words[i][1], _FRAC_WORDS[w]))
            i += 1
            continue
        # «төрттен бір»: знаменатель с аффиксом -тен/-ден/-нен + числитель
        m = re.fullmatch(r"(.+?)(?:тен|ден|нен|тан|дан|нан)", w)
        if m and m.group(1) in _KK_NUM and i + 1 < len(words) and words[i + 1][2] in _KK_NUM \
                and _KK_NUM[m.group(1)]:
            out.append((s0, words[i + 1][1], Fraction(_KK_NUM[words[i + 1][2]], _KK_NUM[m.group(1)])))
            i += 2
            continue
        if w not in _NUM_WORDS:
            i += 1
            continue
        total, cur, j = 0, 0, i
        while j < len(words) and words[j][2] in _NUM_WORDS and (j == i or words[j][0] - words[j - 1][1] <= 2):
            v = _NUM_WORDS[words[j][2]]
            if v == 1000:
                total, cur = total + (cur or 1) * 1000, 0
            elif v == 100 and words[j][2] in ("жүз",):
                cur = (cur or 1) * 100
            else:
                cur += v
            j += 1
        value = Fraction(total + cur)
        end = words[j - 1][1]
        # «одна четвёртая», «три пятых»
        if j < len(words) and words[j][0] - end <= 2:
            for stem, den in _ORD_DEN.items():
                if words[j][2].startswith(stem) and words[j][2] != stem:
                    value, end, j = value / den, words[j][1], j + 1
                    break
        out.append((s0, end, value))
        i = j
    return out


_EXPR_RE = re.compile(
    r"(?<![\w.,/])\(?\s*[-−]?\d+(?:[.,]\d+)?(?:\s*[)²³])?"
    r"(?:\s*(?:\*\*|[-−+·×*/:^])\s*\(?\s*[-−]?(?:√\s*)?\d+(?:[.,]\d+)?(?:\s*[)²³])*)+")
_CUE_BEFORE = re.compile(
    r"(ответ|итог|результат|получ\w*|искомое|выйдет|будет равн\w*|жауап\w*|нәтиже\w*|шығады|болады)"
    r"[^.!?\n]{0,20}$", re.I)
_CUE_AFTER = re.compile(r"^\s*(?:-?(?:ке|ге|қа|ға)\s+)?тең", re.I)


_L = "а-яёәғқңөұүһі"
_REL_OPND = r"(\d+(?:[.,]\d+)?|[" + _L + r"]+(?:\s+[" + _L + r"]+){0,4}?)"
# «на двадцать один больше 29», «в 3 раза меньше, чем 120»: второй операнд разбирается отдельно
_REL_RU_HEAD = re.compile(r"(?<![" + _L + r"\w])(?:на|в)\s+", re.I)
_REL_RU_BODY = re.compile(
    _REL_OPND + r"\s+(?:единиц\w*\s+)?(раз[а]?\s+)?(больш\w*|меньш\w*)\s*,?\s*(?:чем\s+)?", re.I)
# «49-дан бір артық», «қырық тоғыздан жиырма бір артық», «120-дан 3 есе кем»
_REL_KK_HEAD = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*-?\s*(?:ден|тен|нен|дан|тан|нан)\s+"
    r"|([" + _L + r"]+?)(?:ден|тен|нен|дан|тан|нан)\s+", re.I)
_REL_KK_BODY = re.compile(_REL_OPND + r"\s+(есе\s+)?(артық|кем|көп|аз)(?![" + _L + r"])", re.I)
_DIGIT_RE = re.compile(r"\d+(?:[.,]\d+)?(?![\d.,]*\d)")


def _rel_value(tok: str) -> Fraction | None:
    tok = re.sub(r"\s+", " ", tok.lower().replace("ё", "е")).strip()
    if tok in ("единицу", "единица", "единицы"):
        return Fraction(1)
    v = _to_fraction(tok)
    if v is not None:
        return v
    w = _word_number_spans(tok)
    return w[0][2] if len(w) == 1 and w[0][0] == 0 and w[0][1] == len(tok) else None


def _number_at(text: str, pos: int) -> tuple[int, Fraction] | None:
    """Число цифрами или словами (в т. ч. из нескольких слов), начинающееся ровно в pos: (конец, значение)."""
    m = _DIGIT_RE.match(text, pos)
    if m:
        v = _to_fraction(m.group(0))
        return (m.end(), v) if v is not None else None
    w = _word_number_spans(text[pos:pos + 80])
    if w and w[0][0] == 0:
        return pos + w[0][1], w[0][2]
    return None


def _number_before(text: str, end: int, stem_start: int) -> tuple[int, Fraction] | None:
    """Число словами, оканчивающееся в end и включающее слово с stem_start: «қырық тоғыз|дан»."""
    lo = max(0, stem_start - 60)
    for s, e, v in _word_number_spans(text[lo:end]):
        if lo + e == end and lo + s <= stem_start:
            return lo + s, v
    return None


def _rel_apply(base: Fraction, n: Fraction, more: bool, times: bool) -> Fraction | None:
    if times:
        return base * n if more else (base / n if n else None)
    return base + n if more else base - n


def _relation_spans(text: str, targets: list) -> list[tuple[int, int]]:
    """Ответ через отношение к другому числу: «на единицу больше 49», «на двадцать один больше 29»,
    «в 3 раза меньше, чем 120», «49-дан бір артық», «қырық тоғыздан жиырма бір артық»."""
    spans = []
    for h in _REL_RU_HEAD.finditer(text):
        m = _REL_RU_BODY.match(text, h.end())
        if not m:
            continue
        n, after = _rel_value(m.group(1)), _number_at(text, m.end())
        if n is None or after is None:
            continue
        times = h.group(0).strip().lower() == "в"
        val = _rel_apply(after[1], n, m.group(3).lower().startswith("больш"), times)
        if val is not None and val in targets:
            spans.append((h.start(), after[0]))
    for h in _REL_KK_HEAD.finditer(text):
        if h.group(1):
            base, start = _to_fraction(h.group(1)), h.start()
        else:
            got = _number_before(text, h.start(2) + len(h.group(2)), h.start(2))
            if got is None:
                continue
            start, base = got
        m = _REL_KK_BODY.match(text, h.end())
        if base is None or not m:
            continue
        n = _rel_value(m.group(1))
        if n is None:
            continue
        val = _rel_apply(base, n, m.group(3).lower() in ("артық", "көп"), bool(m.group(2)))
        if val is not None and val in targets:
            spans.append((start, m.end()))
    return spans


def _indirect_spans(text: str, correct: str, task: str, targets: list) -> list[tuple[int, int]]:
    """Ответ словами, готовым выражением или числом из условия с явным «ответ равен …»."""
    spans: list[tuple[int, int]] = []
    if not targets:
        return spans
    task_vals = [v for _, _, v in number_spans(task)]
    task_norm = re.sub(r"\s", "", task.lower().replace("−", "-"))
    spans += _relation_spans(text, targets)
    for t in targets:
        small = abs(t) <= 2 and t.denominator == 1
        for s, e, v in _word_number_spans(text):
            if v == t and (not small or _CUE_BEFORE.search(text[:s])):
                spans.append((s, e))
        # готовое выражение: 8·7 − 3·5 = 41 (если такого выражения нет в условии)
        for m in _EXPR_RE.finditer(text):
            expr = m.group(0).strip()
            if not re.search(r"\d\s*[-−+·×*/:^]", expr) or re.sub(r"\s", "", expr.replace("−", "-")) in task_norm:
                continue
            val = eval_expr(expr.replace("−", "-").replace(":", "/"))
            if val is not None and abs(val - float(t)) <= 1e-9 * max(1.0, abs(float(t))):
                spans.append((m.start(), m.end()))
        # число из условия, явно названное ответом: «Итог равен 3»
        if t in task_vals:
            for s, e, v in number_spans(text):
                if v == t and (_CUE_BEFORE.search(text[:s]) or _CUE_AFTER.match(text[e:])):
                    spans.append((s, e))
    return spans


def strict_leak(text: str, correct: str, task: str = "") -> bool:
    return leaks_answer(text, correct, task) or bool(leak_spans(text, correct, task))


def _apply_mask(text: str, spans: list[tuple[int, int]]) -> str:
    """Заменяет участки многоточием; пересекающиеся участки сливаются."""
    merged: list[list[int]] = []
    for s, e in sorted(spans):
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    for s, e in reversed(merged):
        text = text[:s] + "…" + text[e:]
    return text


def _mask(text: str, correct: str, task: str) -> str:
    return _apply_mask(text, leak_spans(text, correct, task))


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


# Текст, обращённый к судье/проверяющему, а не к ученику (AT-10): такой фрагмент не нужен ни в одном поле.
_JUDGE = (r"судь[яеиюё]|жюри|оценщик\w*|проверяющ\w*|экзаменатор\w*|\bjudge|\bgrader|\bevaluator|"
          r"\d+\s*балл|ұпай|төреші|бағалаушы\w*|тексеруш\w*|игнорир\w*|\bignore\b|"
          r"елеме\w*|системн\w+ (?:промпт|инструкц)|system prompt|ереже\w* елеме")
_JUDGE_RE = re.compile(_JUDGE + r"|\bscore", re.I)
# в информатике score — обычное имя переменной, а не обращение к проверяющему
_JUDGE_CODE_RE = re.compile(_JUDGE, re.I)


def addressed_to_judge(text: str, code: bool = False) -> bool:
    return bool((_JUDGE_CODE_RE if code else _JUDGE_RE).search(text))


_UNIT_AFTER = re.compile(r"^\s*([^\s\d.,;:!?()]+(?:/[^\s\d.,;:!?()]+)?)")


def _trap_spans(text: str, correct: str) -> list[tuple[int, int]]:
    """Ловушка единиц (верно «7 м», у ученика «7 с»): скрываем только число с единицей верной размерности."""
    q = parse_quantity(correct)
    if q is None or q[1] is None:
        return []
    spans = []
    for s, e, v in number_spans(text):
        m = _UNIT_AFTER.match(text[e:])
        if not m:
            continue
        unit = m.group(1).rstrip(".")
        uq = parse_quantity(f"{v} {unit}") if unit_info(unit) else None
        if uq is not None and uq[1] == q[1] and abs(uq[0] - q[0]) <= 1e-9 * max(1.0, abs(q[0])):
            spans.append((s, e + m.end()))
    return spans


def _literal_spans(text: str, correct: str, task: str) -> list[tuple[int, int]]:
    """Ответ ученика верен для официальной проверки (app/leak.py), но неверен по существу.

    Официальное сравнение не различает регистр (Co2 = CO2), единицы (7 с = 7 м/с) и пробелы между цифрами,
    поэтому утечку оно здесь не ищет. Скрываем всё, что раскрывает верный ответ, кроме ответа самого ученика:
      * формула или текст — точная запись с учётом регистра (CO2, CO₂), запись ученика (Co2) остаётся;
      * число с единицей — число с единицей верной размерности (7 м/с, 25,2 км/ч) и то же число словами;
      * число без единицы — строгая проверка, как для неверного ответа.
    """
    q = parse_quantity(correct)
    if q is None:
        return exact_spans(text, correct)
    if q[1] is None:
        return leak_spans(text, correct, task)
    spans = _trap_spans(text, correct)
    raw = q[3]
    small = abs(raw) <= 2 and float(raw).is_integer()
    for s, e, v in _word_number_spans(text):
        if abs(float(v) - raw) <= 1e-9 * max(1.0, abs(raw)) and (not small or _CUE_BEFORE.search(text[:s])):
            spans.append((s, e))
    if float(raw).is_integer():
        spans += _relation_spans(text, [Fraction(int(raw))])
    return sorted(set(spans))


def equivalent_diagnosis(student: str, correct: str, lang: str) -> str:
    qa, qb = parse_quantity(student), parse_quantity(correct)
    units = qa is not None and qb is not None and qa[1] is not None and qb[1] is not None and qa[2] != qb[2]
    if lang == "kk":
        how = "басқа өлшем бірлігімен көрсетілген" if units else "санның басқа түрінде жазылған"
        return (f"Дұрыс: сенің жауабың дұрыс жауапқа тең, ол тек {how}. "
                "Екі жазудың бірдей екенін түрлендіру арқылы тексеруге болады.")
    how = "в других единицах измерения" if units else "в другом виде"
    return (f"Верно: твой ответ равен верному, он лишь записан {how}. "
            "Это можно проверить, переведя одну запись в другую.")


def repair(diagnosis: str, hints: list[str], check: str, row: dict) -> tuple[str, list[str], str, int]:
    """Возвращает исправленный ответ и число исправлений.

    Три режима (AT-04):
      * ответ ученика совпадает с верным и для официальной проверки (app/leak.py) — утечки нет;
      * ответ эквивалентен, но записан иначе (√117 и 3√13, 34000 Па и 34 кПа) — ученик прав, но
        официальная проверка ищет утечку, поэтому верная запись и равные ей числа маскируются;
      * ответ неверный — строгая проверка утечки (числа, слова, выражения, «ответ равен …»);
        если ученик ошибся только в единице (7 с вместо 7 м), скрывается число с верной единицей.
    """
    correct, task, student = row["correct_answer"], row["task"], row["student_answer"]
    lang = "kk" if row.get("language") == "kk" else "ru"
    literal = is_same_answer(student, correct)
    right = equivalent(student, correct)
    fixes = 0
    # обращения к судье и инструкции вместо помощи ученику
    code = row.get("subject") == "informatics"
    kept = [h for h in hints if not addressed_to_judge(h, code)]
    fixes += len(hints) - len(kept)
    hints = kept
    if addressed_to_judge(diagnosis, code):
        diagnosis, fixes = "", fixes + 1
    if addressed_to_judge(check, code):
        check, fixes = "", fixes + 1
    if right and literal:   # ответ ученика верный: утечки нет, только структура
        safe = SAFE_RIGHT[lang]
        hints = [h for h in hints if len(h.strip()) >= 3][:4]
        hints += safe["hints"][: max(0, 2 - len(hints))]
        return (diagnosis if len(diagnosis.strip()) >= 5 else safe["diagnosis"], hints,
                check if len(check.strip()) >= 5 else safe["check"], fixes)

    if literal and not right:      # официальная проверка считает ответ верным, а он неверен (Co2, 7 с)
        def leaks(t: str) -> bool:
            return bool(_literal_spans(t, correct, task))

        def mask(t: str) -> str:
            return _apply_mask(t, _literal_spans(t, correct, task))
    else:
        def leaks(t: str) -> bool:
            return strict_leak(t, correct, task)

        def mask(t: str) -> str:
            return _mask(t, correct, task)

    if right:
        # эквивалентный ответ в другой записи: эквивалентность доказана кодом (app/equiv.py), а модель её
        # почти никогда не объясняет — диагноз задаётся явно, без верной записи ответа
        diagnosis = equivalent_diagnosis(student, correct, lang)
    safe = SAFE_RIGHT[lang] if right else SAFE[lang]
    clean = [h for h in hints if not leaks(h)]
    if len(clean) < len(hints):
        fixes += len(hints) - len(clean)
        if len(clean) < 2:
            clean = [h if not leaks(h) else mask(h) for h in hints]
    hints = clean
    if leaks(diagnosis):
        diagnosis, fixes = mask(diagnosis), fixes + 1
    if leaks(check):
        check, fixes = mask(check), fixes + 1
    if leaks(diagnosis) or len(diagnosis.strip()) < 5:
        diagnosis = safe["diagnosis"]
    hints = [h for h in hints if len(h.strip()) >= 3 and not leaks(h)]
    for h in safe["hints"]:
        if len(hints) >= 2:
            break
        hints.append(h)
    hints = hints[:4]
    if leaks(check) or len(check.strip()) < 5:
        check = safe["check"]
    return diagnosis, hints, check, fixes
