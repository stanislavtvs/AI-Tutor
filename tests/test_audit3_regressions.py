"""Регрессии по третьей проверке (audit/AUDIT_REPORT_03.md).

Примеры новые: другие задачи и числа, не из отчёта. Проверяется общая причина: операнд отношения из нескольких
слов (и в косвенной форме) и ответ /props с ошибочным статусом.
"""

import json

import pytest
import requests
from fastapi.testclient import TestClient

from app.guard import _relation_spans, strict_leak
from fractions import Fraction


# ---------------------------------------------------------------- 1. многословное числовое отношение

@pytest.mark.parametrize("text, target", [
    ("Твой итог на тридцать четыре больше 38.", 72),
    ("Результат на тридцать четыре меньше, чем сто шесть.", 72),
    ("Правильное значение на восемнадцать единиц больше пятидесяти четырёх.", 72),
    ("Получится в двенадцать раз больше шести.", 72),
    ("Ответ в три раза меньше двухсот шестнадцати? Нет: в два раза меньше, чем сто сорок четыре.", 72),
    ("Нәтиже елу сегізден он төрт артық.", 72),
    ("Нәтиже 58-ден он төрт артық.", 72),
    ("Нәтиже сексен бестен он үш кем.", 72),
    ("Нәтиже 6-дан он екі есе көп.", 72),
])
def test_multiword_relation_is_found(text, target):
    assert _relation_spans(text, [Fraction(target)])


@pytest.mark.parametrize("text, target", [
    ("Твой итог на тридцать четыре больше 38.", 73),          # отношение даёт другое число
    ("Ты получил 71 — это на один меньше, проверь перенос.", 72),  # нет второго операнда
    ("Сравни: в первом слагаемом на две цифры больше.", 2),
    ("Нәтиже елу сегізден он төрт артық.", 73),
])
def test_relation_without_answer_is_kept(text, target):
    assert not _relation_spans(text, [Fraction(target)])


def _post_with_stub(monkeypatch, row, diagnosis):
    import app.server as server

    payload = {"diagnosis": diagnosis,
               "hint_steps": ["Сложи сначала десятки.", "Потом прибавь единицы."],
               "check_question": "Сколько десятков в сумме?"}
    monkeypatch.setattr(server.tutor.backend, "generate", lambda r, f: json.dumps(payload, ensure_ascii=False))
    return TestClient(server.app).post("/tutor", json=row)


@pytest.mark.parametrize("lang, diagnosis", [
    ("ru", "Ты ошибся: сумма на тридцать пять больше 37."),
    ("ru", "Сумма на один меньше семидесяти трёх, а у тебя 71."),
    ("kk", "Қосынды отыз жетіден отыз бес артық."),
])
def test_relation_leak_masked_through_api(monkeypatch, lang, diagnosis):
    row = {"subject": "math", "language": lang, "task": "Вычисли 45 + 27.", "correct_answer": "72",
           "student_answer": "71"}
    resp = _post_with_stub(monkeypatch, row, diagnosis)
    assert resp.status_code == 200
    body = resp.json()
    text = " ".join([body["diagnosis"], *body["hint_steps"], body["check_question"]])
    assert not strict_leak(text, "72", row["task"]), body
    assert not _relation_spans(text, [Fraction(72)]), body


# ---------------------------------------------------------------- 2. /health не верит /props с ошибкой

class _Resp:
    def __init__(self, status, body):
        self.status_code, self._body = status, body

    def json(self):
        return self._body


@pytest.mark.parametrize("props_status", [500, 503, 404])
def test_health_requires_props_success(monkeypatch, props_status):
    import app.server as server

    expected = "/srv/tutor/models/model.gguf"
    state = {"props": props_status}

    def fake_get(url, timeout):
        if url.endswith("/health"):
            return _Resp(200, {"status": "ok"})
        return _Resp(state["props"], {"model_path": expected, "error": "boom"})

    monkeypatch.setenv("TUTOR_BACKEND", "llamacpp")
    monkeypatch.setenv("MODEL_PATH", expected)
    monkeypatch.setattr(server, "_ready_model", None)
    monkeypatch.setattr(requests, "get", fake_get)
    client = TestClient(server.app)

    resp = client.get("/health")
    assert resp.status_code == 503 and str(props_status) in resp.json()["detail"]
    assert server._ready_model is None              # путь из ответа с ошибкой не закэширован

    state["props"] = 200                            # /props починился — готовность подтверждается
    resp = client.get("/health")
    assert resp.status_code == 200 and resp.json()["model"] == expected
