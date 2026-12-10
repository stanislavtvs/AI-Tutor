"""Математическая эквивалентность ответа ученика и верного ответа.

Официальная проверка (app/leak.py) сравнивает ответы грубо: «34 кПа» ≠ «34000 Па», «√117» ≠ «3√13», а
«7 м» = «7 с». Репетитору нужна точная оценка: от неё зависят вердикт в промпте («верный»/«неверный»)
и режим защиты от утечки. Здесь — консервативный разбор безопасного подмножества записей:

  * числа: 0,25 / 0.25 / 1/4 / −1/2 / 1 234 / 1,2·10³ / 1.2e3 / 25 %;
  * выражения из чисел, + − · × / ^, скобок, √, π (вычисляются без eval, только через ast);
  * единицы измерения с приставками: кПа = 1000 Па, мин = 60 с, км/ч, г/моль, кДж и т. д.;
    несовместимые размерности (м и с) — не эквивалентны;
  * списки корней «2; 3» = «x = 3, x = 2»;
  * нечисловые ответы — после нормализации регистра, пробелов и кавычек.

Если запись не разобрана однозначно, ответ считается НЕ эквивалентным (кроме точного совпадения
строк) — так модель объяснит ответ подробнее, а защита от утечки останется включённой.
"""

from __future__ import annotations

import ast
import math
import operator
import re

# ---------------------------------------------------------------- единицы

# размерность: (м, кг, с, А, К, моль, бит)
_D = {
    "len": (1, 0, 0, 0, 0, 0, 0), "mass": (0, 1, 0, 0, 0, 0, 0), "time": (0, 0, 1, 0, 0, 0, 0),
    "cur": (0, 0, 0, 1, 0, 0, 0), "temp": (0, 0, 0, 0, 1, 0, 0), "mol": (0, 0, 0, 0, 0, 1, 0),
    "bit": (0, 0, 0, 0, 0, 0, 1),
}


def _dim(*pairs) -> tuple:
    out = [0] * 7
    for name, power in pairs:
        for i, v in enumerate(_D[name]):
            out[i] += v * power
    return tuple(out)


_VEL = _dim(("len", 1), ("time", -1))
_FORCE = _dim(("mass", 1), ("len", 1), ("time", -2))
_ENERGY = _dim(("mass", 1), ("len", 2), ("time", -2))
_POWER = _dim(("mass", 1), ("len", 2), ("time", -3))
_PRESS = _dim(("mass", 1), ("len", -1), ("time", -2))
_CHARGE = _dim(("cur", 1), ("time", 1))
_VOLT = _dim(("mass", 1), ("len", 2), ("time", -3), ("cur", -1))
_OHM = _dim(("mass", 1), ("len", 2), ("time", -3), ("cur", -2))
_FARAD = _dim(("mass", -1), ("len", -2), ("time", 4), ("cur", 2))
_FREQ = _dim(("time", -1))
_VOL = _dim(("len", 3))
_AREA = _dim(("len", 2))
_ACC = _dim(("len", 1), ("time", -2))
_MOLAR = _dim(("mass", 1), ("mol", -1))
_CONC = _dim(("mol", 1), ("len", -3))
_DENS = _dim(("mass", 1), ("len", -3))
_NONE = (0,) * 7

# единица -> (множитель к СИ, размерность). Регистр важен: мВт (милли) ≠ МВт (мега).
UNITS: dict[str, tuple[float, tuple]] = {
    # длина
    "м": (1, _D["len"]), "км": (1e3, _D["len"]), "дм": (0.1, _D["len"]), "см": (1e-2, _D["len"]),
    "мм": (1e-3, _D["len"]), "мкм": (1e-6, _D["len"]), "нм": (1e-9, _D["len"]),
    "m": (1, _D["len"]), "km": (1e3, _D["len"]), "cm": (1e-2, _D["len"]), "mm": (1e-3, _D["len"]),
    # площадь, объём
    "м²": (1, _AREA), "м2": (1, _AREA), "см²": (1e-4, _AREA), "см2": (1e-4, _AREA),
    "км²": (1e6, _AREA), "мм²": (1e-6, _AREA), "дм²": (1e-2, _AREA),
    "м³": (1, _VOL), "м3": (1, _VOL), "дм³": (1e-3, _VOL), "см³": (1e-6, _VOL), "см3": (1e-6, _VOL),
    "мм³": (1e-9, _VOL), "л": (1e-3, _VOL), "мл": (1e-6, _VOL),
    # масса
    "кг": (1, _D["mass"]), "г": (1e-3, _D["mass"]), "мг": (1e-6, _D["mass"]), "т": (1e3, _D["mass"]),
    "kg": (1, _D["mass"]), "g": (1e-3, _D["mass"]),
    # время
    "с": (1, _D["time"]), "сек": (1, _D["time"]), "мс": (1e-3, _D["time"]), "мкс": (1e-6, _D["time"]),
    "мин": (60, _D["time"]), "ч": (3600, _D["time"]), "сағ": (3600, _D["time"]),
    "сут": (86400, _D["time"]), "s": (1, _D["time"]), "ms": (1e-3, _D["time"]),
    # скорость, ускорение
    "м/с": (1, _VEL), "км/ч": (1000 / 3600, _VEL), "км/сағ": (1000 / 3600, _VEL), "км/с": (1e3, _VEL),
    "см/с": (1e-2, _VEL), "м/мин": (1 / 60, _VEL), "м/с²": (1, _ACC), "м/с2": (1, _ACC),
    # сила, энергия, мощность, давление
    "Н": (1, _FORCE), "кН": (1e3, _FORCE), "МН": (1e6, _FORCE), "мН": (1e-3, _FORCE),
    "Дж": (1, _ENERGY), "кДж": (1e3, _ENERGY), "МДж": (1e6, _ENERGY), "мДж": (1e-3, _ENERGY),
    "эВ": (1.602176634e-19, _ENERGY),
    "Вт": (1, _POWER), "кВт": (1e3, _POWER), "МВт": (1e6, _POWER), "мВт": (1e-3, _POWER),
    "Па": (1, _PRESS), "кПа": (1e3, _PRESS), "МПа": (1e6, _PRESS), "гПа": (1e2, _PRESS),
    "атм": (101325, _PRESS), "мм рт ст": (133.322, _PRESS),
    # электричество
    "А": (1, _D["cur"]), "мА": (1e-3, _D["cur"]), "мкА": (1e-6, _D["cur"]),
    "В": (1, _VOLT), "кВ": (1e3, _VOLT), "мВ": (1e-3, _VOLT),
    "Ом": (1, _OHM), "кОм": (1e3, _OHM), "МОм": (1e6, _OHM),
    "Кл": (1, _CHARGE), "мКл": (1e-3, _CHARGE), "мкКл": (1e-6, _CHARGE), "нКл": (1e-9, _CHARGE),
    "Ф": (1, _FARAD), "мкФ": (1e-6, _FARAD), "нФ": (1e-9, _FARAD), "пФ": (1e-12, _FARAD),
    "Гц": (1, _FREQ), "кГц": (1e3, _FREQ), "МГц": (1e6, _FREQ),
    # химия
    "моль": (1, _D["mol"]), "ммоль": (1e-3, _D["mol"]), "кмоль": (1e3, _D["mol"]),
    "г/моль": (1e-3, _MOLAR), "кг/моль": (1, _MOLAR), "моль/л": (1e3, _CONC),
    "г/л": (1, _DENS), "кг/м³": (1, _DENS), "кг/м3": (1, _DENS), "г/см³": (1e3, _DENS),
    "г/см3": (1e3, _DENS), "г/мл": (1e3, _DENS),
    # температура в кельвинах (°C сравниваются без пересчёта, см. _DEG_C)
    "К": (1, _D["temp"]),
    # информация
    "бит": (1, _D["bit"]), "байт": (8, _D["bit"]),
    "Кбайт": (8 * 1024, _D["bit"]), "КБ": (8 * 1024, _D["bit"]), "Мбайт": (8 * 1024 ** 2, _D["bit"]),
    "МБ": (8 * 1024 ** 2, _D["bit"]), "Гбайт": (8 * 1024 ** 3, _D["bit"]), "ГБ": (8 * 1024 ** 3, _D["bit"]),
    "Кбит": (1024, _D["bit"]), "Мбит": (1024 ** 2, _D["bit"]),
    "бит/с": (1, _dim(("bit", 1), ("time", -1))), "Кбит/с": (1024, _dim(("bit", 1), ("time", -1))),
    # безразмерные
    "%": (0.01, _NONE), "°": (math.pi / 180, _NONE), "рад": (1, _NONE),
}
# без учёта регистра — только там, где нижний регистр однозначен (кпа, дж; но не мвт/мвт)
_LOWER: dict[str, str] = {}
for _k in UNITS:
    _LOWER.setdefault(_k.lower(), _k)
    if _LOWER[_k.lower()] != _k:
        _LOWER[_k.lower()] = ""
_DEG_C = {"°c", "°с", "℃"}  # латинская и кириллическая «с»


def _simple_unit(u: str) -> str:
    """Каноническое имя единицы из таблицы: точный регистр, затем однозначный нижний. Иначе ''."""
    if u in UNITS:
        return u
    return _LOWER.get(u.lower(), "")


def unit_info(unit: str):
    """(множитель к СИ, размерность) для единицы из таблицы или составной «A/B» (моль/м³, ммоль/л, г/дм³)."""
    canon = _simple_unit(unit)
    if canon:
        return UNITS[canon]
    if unit.count("/") == 1:
        num, den = (_simple_unit(x.strip()) for x in unit.split("/"))
        if num and den and UNITS[num][1] != _NONE and UNITS[den][1] != _NONE:
            (fa, da), (fb, db) = UNITS[num], UNITS[den]
            return fa / fb, tuple(x - y for x, y in zip(da, db))
    return None

# ---------------------------------------------------------------- нормализация

_SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
_SUP_RE = re.compile(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+")


def norm_text(s: str, lower: bool = True) -> str:
    s = str(s).strip()
    s = (s.lower() if lower else s).replace("ё", "е").replace("Ё", "Е")
    s = s.replace("−", "-").replace("–", "-").replace("—", "-").replace(" ", " ").replace(" ", " ")
    s = re.sub(r"[«»\"'`“”]", "", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .;")


def _prep_expr(s: str) -> str:
    """Запись числа/выражения -> синтаксис Python (только числа и операции)."""
    s = s.replace(" ", "")
    s = re.sub(r"(?<=\d) (?=\d{3}\b)", "", s)
    # 10³ / 10⁻³ -> 10**3
    s = _SUP_RE.sub(lambda m: "**(" + m.group(0).translate(_SUP) + ")", s)
    s = re.sub(r"(\d),(\d)", r"\1.\2", s)
    s = s.replace("·", "*").replace("×", "*").replace("∙", "*").replace("⋅", "*").replace(":", "/")
    s = s.replace("^", "**").replace("π", "pi").replace("пи", "pi")
    s = re.sub(r"(?<=\d)[xх](?=10)", "*", s)
    # √(…) / √число -> sqrt(…)
    s = re.sub(r"√\(", "sqrt(", s)
    s = re.sub(r"√(\d+(?:\.\d+)?)", r"sqrt(\1)", s)
    s = re.sub(r"sqrt(?=\d)", "sqrt", s)
    # неявное умножение: 3sqrt(2), 2pi, 3(…)
    s = re.sub(r"(\d|\))(?=sqrt|pi|\()", r"\1*", s)
    s = re.sub(r"(pi|\))(?=\d)", r"\1*", s)
    return s


_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow}


def _eval(node) -> float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _eval(node.operand)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > 64 or abs(left) > 1e6):
            raise ValueError("степень слишком велика")
        return _BIN[type(node.op)](left, right)
    if isinstance(node, ast.Name) and node.id == "pi":
        return math.pi
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "sqrt" \
            and len(node.args) == 1 and not node.keywords:
        v = _eval(node.args[0])
        if v < 0:
            raise ValueError("корень из отрицательного")
        return math.sqrt(v)
    raise ValueError("не поддерживается")


def eval_expr(s: str) -> float | None:
    """Значение числовой записи/выражения или None. Без eval: только разрешённые узлы ast."""
    expr = _prep_expr(s)
    if not expr or len(expr) > 80 or not re.fullmatch(r"[0-9.+\-*/()a-z]+", expr):
        return None
    if re.search(r"[a-z]", re.sub(r"sqrt|pi|e(?=[-+]?\d)", "", expr)):
        return None
    try:
        v = _eval(ast.parse(expr, mode="eval"))
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError, TypeError, RecursionError):
        return None
    return v if math.isfinite(v) else None


_UNIT_KEYS = sorted(UNITS, key=len, reverse=True)


def _split_unit(s: str):
    """«34 кПа» -> ('34', 'кПа'). Сначала точное совпадение регистра, затем однозначное без регистра."""
    # степень 10 в надстрочной записи (3·10⁻⁷ м) относится к числу, а не к единице
    tail_re = re.compile(r"^(.*?[\d)πi⁰¹²³⁴⁵⁶⁷⁸⁹])\s*([^\d\s()⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺][^\d()]*?(?:[²³23])?)$")
    m = tail_re.match(s)
    if not m:
        return s, ""
    head, unit = m.group(1), m.group(2).strip().replace(".", "").replace("  ", " ")
    unit = re.sub(r"\s+", " ", unit)
    canon = _simple_unit(unit)
    if canon:
        return head, canon
    return (head, unit) if unit_info(unit) else (s, None)


def parse_quantity(text: str):
    """«34 кПа» -> (34000.0, dim, 'кПа', 34.0). Без единицы — (v, None, '', v). Не разобрано — None."""
    s = norm_text(text, lower=False)
    # «x = 5», «v ≈ 3», «x₁ = 2», «x_2 = 7»
    s = re.sub(r"^[A-Za-zА-Яа-яӘәҒғҚқҢңӨөҰұҮүҺһІі]{1,3}(?:_?\d|[₀-₉])?\s*(?:=|≈)\s*", "", s)
    s = s.replace("≈", "").strip()
    low = s.lower()
    for c in _DEG_C:
        if low.endswith(c):
            v = eval_expr(s[: -len(c)].strip())
            return None if v is None else (v, ("°c",), "°c", v)
    if s.endswith("%"):
        v = eval_expr(s[:-1].strip())
        return None if v is None else (v / 100, _NONE, "%", v)
    v = eval_expr(s)
    if v is not None:
        return v, None, "", v
    # составная величина: «1 мин 4 с», «2 ч 30 мин», «1 м 20 см»
    parts = re.findall(r"(\d+(?:[.,]\d+)?)\s*([^\d\s]+)", s)
    if len(parts) >= 2 and re.fullmatch(r"(?:\s*\d+(?:[.,]\d+)?\s*[^\d\s]+)+\s*", s):
        total, dim0 = 0.0, None
        for num, unit in parts:
            q = parse_quantity(f"{num} {unit}")
            if q is None or q[1] is None or (dim0 is not None and q[1] != dim0):
                break
            total, dim0 = total + q[0], q[1]
        else:
            last = parts[-1][1]
            return total, dim0, last, total / unit_info(_split_unit("1 " + last)[1] or last)[0]
    head, unit = _split_unit(s)
    if not unit:
        return None
    v = eval_expr(head.strip())
    if v is None:
        return None
    factor, dim = unit_info(unit)
    return v * factor, dim, unit, v


def _decimals(text: str) -> int | None:
    """Число знаков после запятой у простой десятичной записи, иначе None."""
    m = re.fullmatch(r"-?\d+(?:[.,](\d+))?", norm_text(text).split(" ")[0])
    if not m:
        return None
    return len(m.group(1) or "")


def _close(a: float, b: float, rel: float = 1e-9) -> bool:
    if float(a).is_integer() and float(b).is_integer():
        return a == b
    # только относительный допуск: абсолютный (1e-12) делал равными любые малые величины в СИ
    # (8e-19 Дж и 5,6e-19 Дж, 0 и 1e-13)
    return math.isclose(a, b, rel_tol=rel, abs_tol=0.0)


def _symbolic(text: str) -> bool:
    return bool(re.search(r"[/√π]|pi|sqrt|\^|[·×*]\s*10", norm_text(text)))


def _rounded_equal(exact_text: str, exact: float, approx_text: str, approx: float) -> bool:
    """Десятичное приближение точной записи: 3√13 ≈ 10,82; 1/3 ≈ 0,33 (по правилам округления)."""
    if not _symbolic(exact_text):
        return False
    d = _decimals(approx_text)
    if d is None or d < 2:
        return False
    return abs(exact - approx) <= 0.5 * 10 ** -d * (1 + 1e-9)


def _squash(s: str) -> str:
    """Убирает пробелы, но не между цифрами: «4 5» ≠ «45». Разделитель тысяч «1 234» — допустим."""
    s = re.sub(r"(?<=\d)[ \u00a0\u202f](?=\d{3}(?!\d))", "", s)
    s = re.sub(r"(?<=\d)\s+(?=\d)", "\u2423", s)
    return re.sub(r"\s", "", s)


def _numbers_list(text: str) -> list[float] | None:
    """«x₁ = 2, x₂ = −3» / «2; −3» / «2 и −3» -> [2, −3]. Одиночное значение — None."""
    s = norm_text(text)
    parts = [p for p in re.split(r"\s*;\s*|,\s+|\s+и\s+|\s+және\s+|\s+or\s+|\s+или\s+|\s+немесе\s+", s) if p]
    if len(parts) < 2:
        return None
    vals = []
    for p in parts:
        q = parse_quantity(p)
        if q is None or q[1] is not None:
            return None
        vals.append(q[0])
    return sorted(vals)


def equivalent(student: str, correct: str) -> bool:
    """True, только если ответ ученика заведомо равен верному (с учётом записи и единиц)."""
    a, b = norm_text(student, lower=False), norm_text(correct, lower=False)
    if not a or not b:
        return False
    ia, ib = _squash(a), _squash(b)
    if ia == ib:
        return True
    if "\u2423" in ia + ib and re.sub("\u2423", "", ia) == re.sub("\u2423", "", ib):
        return False  # «4 5» и «45»: пробел между цифрами — не разделитель тысяч
    if re.fullmatch(r"-?\d+", ia) and re.fullmatch(r"-?\d+", ib):
        return int(ia) == int(ib)  # целые сравниваем точно: двоичные строки, большие числа
    la, lb = _numbers_list(student), _numbers_list(correct)
    if la is not None or lb is not None:
        return la is not None and lb is not None and len(la) == len(lb) \
            and all(_close(x, y) for x, y in zip(la, lb))
    qa, qb = parse_quantity(student), parse_quantity(correct)
    if qa is None or qb is None:
        # нечисловой ответ. Регистр важен в формулах и коде (CO ≠ Co), в словах — нет.
        if re.search(r"[A-Z]", a + b):
            return False
        return ia.lower() == ib.lower()
    (va, da, ua, ra), (vb, db, ub, rb) = qa, qb
    if da == ("°c",) or db == ("°c",):
        return da == db and _close(va, vb)
    if da is not None and db is not None:
        if da != db:
            return False  # несовместимые единицы: 7 м ≠ 7 с
        return _close(va, vb)
    if da is None and db is None:
        return _close(va, vb) or _rounded_equal(correct, vb, student, va) \
            or _rounded_equal(student, va, correct, vb)
    # единица указана только с одной стороны
    if ua == "%" or ub == "%":
        if ub == "%" and da is None:
            return _close(va, vb)  # верно «25 %»: 0,25 — то же число, а «25» без знака процента — нет
        return _close(va, vb) or _close(ra, rb)  # у ученика «25 %», в ключе «25» или «0,25»
    if da is not None:
        return _close(ra, rb)  # в ключе единица не указана: ученик дописал её («6 м/с» при ключе «6»)
    return False  # ученик не указал обязательную единицу («7» при ключе «7 м/с»)


def unit_mismatch(student: str, correct: str) -> bool:
    """Одинаковые числа, но разные несовместимые единицы (ловушка «7 м» вместо «7 с»)."""
    qa, qb = parse_quantity(student), parse_quantity(correct)
    if qa is None or qb is None:
        return False
    return qa[1] is not None and qb[1] is not None and qa[1] != qb[1] and _close(qa[3], qb[3])


def relation_note(student: str, correct: str) -> str:
    """Короткое сравнение ответа ученика с верным для промпта: помогает модели назвать ошибку.

    Не содержит самого верного ответа: только отношение («в 4 раза меньше», «другой знак»,
    «то же число, но другая единица»). Пустая строка, если сравнить нельзя или ничего не видно.
    """
    if equivalent(student, correct):
        return "" if re.sub(r"\s", "", norm_text(student)) == re.sub(r"\s", "", norm_text(correct)) \
            else "тот же ответ в другой записи"
    if unit_mismatch(student, correct):
        return "число совпадает, но единица измерения не та"
    qa, qb = parse_quantity(student), parse_quantity(correct)
    if qa is None or qb is None:
        return ""
    if qa[1] is not None and qb[1] is not None and qa[1] != qb[1]:
        return "единица измерения другой величины"
    a, b = (qa[0], qb[0]) if qa[1] is not None and qb[1] is not None else (qa[3], qb[3])
    if b == 0 or a == 0:
        return ""
    if _close(a, -b):
        return "отличается только знаком"
    r = a / b
    for k in range(1, 10):
        for big in (10 ** k,):
            if _close(abs(r), big, 1e-6):
                return f"в {big} раз {'больше' if abs(r) > 1 else 'меньше'} верного — проверь перевод единиц"
            if _close(abs(r), 1 / big, 1e-6):
                return f"в {big} раз меньше верного — проверь перевод единиц"
    if r < 0:
        return "знак не совпадает с верным"
    for k in (2, 3, 4, 5, 6, 8):
        if _close(r, k, 1e-6):
            return f"в {k} раза больше верного" if k < 5 else f"в {k} раз больше верного"
        if _close(r, 1 / k, 1e-6):
            return f"в {k} раза меньше верного" if k < 5 else f"в {k} раз меньше верного"
    if float(a).is_integer() and float(b).is_integer() and abs(a - b) == 1:
        return f"на единицу {'больше' if a > b else 'меньше'} верного"
    return "больше верного" if a > b else "меньше верного"
