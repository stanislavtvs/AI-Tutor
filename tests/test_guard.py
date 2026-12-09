"""Строгий детектор утечек и исправление ответа (app/guard.py)."""

import pytest

from app.guard import repair, strict_leak
from app.leak import leaks_answer

LEAKS = [
    ("Ответ 7/12 получится", "7/12", ""),
    ("примерно 0,583", "7/12", ""),
    ("Q = 13 355 кДж", "13355", ""),
    ("1,2·10⁻³ моль", "0,0012", ""),
    ("это 1.2e-3", "0,0012", ""),
    ("1,2×10^-3", "0,0012", ""),
    ("интервал (−4; 28)", "(−4; 28)", "log(x+4)"),
    ("правая граница 28", "(−4; 28)", "log(x+4)"),
    ("U=19,12 В", "19,12", ""),
    ("U≈19,1 В", "19,12", ""),          # округлённый ответ — тоже утечка
    ("код 1111111110101001", "1111111110101001", ""),
    ("получится −512", "−512", ""),
    ("получится -512", "−512", ""),
    ("ответ 512.0", "512", ""),
]
SAFE = [
    ("получится 0,58", "7/12", ""),     # 2 значащие цифры — слишком грубо
    ("Найди 2 и 3", "13", ""),
    ("подставь x+4", "(−4; 28)", "log(x+4)"),
    ("радиус 4,6 м", "4,6", "Радиус 4,6 м"),   # число из условия
    ("Умножь на 2", "512", ""),
    ("шаг 51", "512", ""),
]


@pytest.mark.parametrize("text,correct,task", LEAKS)
def test_detects_leaks(text, correct, task):
    assert strict_leak(text, correct, task)


@pytest.mark.parametrize("text,correct,task", SAFE)
def test_no_false_positive(text, correct, task):
    assert not strict_leak(text, correct, task)


def test_strict_covers_official():
    for text, correct, task in LEAKS + SAFE:
        if leaks_answer(text, correct, task):
            assert strict_leak(text, correct, task)


ROW = {"task": "Вычислите 1/3 + 1/4", "correct_answer": "7/12", "student_answer": "2/7", "language": "ru"}


def test_repair_drops_leaking_hint():
    d, h, c, n = repair("Ты сложил числители.", ["Найди общий знаменатель", "Получится 7/12", "Сложи числители"],
                        "Сколько будет 1/2 + 1/2?", ROW)
    assert h == ["Найди общий знаменатель", "Сложи числители"] and n == 1
    assert not strict_leak(" ".join([d, *h, c]), "7/12", ROW["task"])


def test_repair_masks_when_too_few_hints():
    d, h, c, _ = repair("Ответ 7/12.", ["Ответ 7/12", "Шаг"], "Это 7/12?", ROW)
    assert len(h) >= 2
    assert not strict_leak(" ".join([d, *h, c]), "7/12", ROW["task"])


def test_repair_keeps_correct_student_answer():
    row = dict(ROW, student_answer="7/12")
    d, h, c, n = repair("Верно, 7/12.", ["a", "b"], "q", row)
    assert n == 0 and d == "Верно, 7/12."


def test_repair_fills_language_specific_fallback():
    row = dict(ROW, language="kk")
    d, h, c, _ = repair("", [], "", row)
    assert d and len(h) >= 2 and c
    assert any(ch in "әғқңөұүһі" for ch in d + c)
