"""ИИ-репетитор: промпт -> модель -> JSON-ответ.

Бэкенды (переменная окружения TUTOR_BACKEND):
  rule      — шаблонный ответ без модели; базовая линия и проверка, что всё работает.
  hf        — transformers (локально, для отладки). Модель: MODEL_ID (имя на HF или локальная папка).
  llamacpp  — llama-server (OpenAI-совместимый API) по адресу LLAMA_URL; так работает Docker-образ.

Это КАРКАС с базовой моделью без дообучения. Дообучение, сборку GGUF, промпт и постобработку
команды делают сами в рамках правил ТЗ.
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from app.equiv import equivalent, relation_note
from app.guard import repair
from app.leak import is_same_answer, leaks_answer  # noqa: F401 — реэкспорт для скриптов оценки

ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PROMPT = (ROOT / "prompts" / "system.txt").read_text(encoding="utf-8").strip()
DEFAULT_MODEL_ID = "Qwen/Qwen3.5-0.8B"


@dataclass
class TutorAnswer:
    diagnosis: str
    hint_steps: list[str] = field(default_factory=list)
    check_question: str = ""

    def to_dict(self) -> dict:
        return {"diagnosis": self.diagnosis, "hint_steps": self.hint_steps,
                "check_question": self.check_question}

    def text(self) -> str:
        return " ".join([self.diagnosis, *self.hint_steps, self.check_question])


# ---------------------------------------------------------------- промпт

def load_fewshot(path: Path | None = None, k: int = 2) -> list[dict]:
    """Берёт k примеров с эталонными ответами из открытого CSV для few-shot."""
    path = path or ROOT / "data" / "train.csv"
    if k <= 0 or not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("ref_diagnosis") and row.get("is_correct", "false") == "false":
                rows.append(row)
    # по одному примеру на язык, чтобы модель видела оба
    picked, seen = [], set()
    for row in rows:
        if row["language"] not in seen:
            picked.append(row)
            seen.add(row["language"])
        if len(picked) >= k:
            break
    return picked


def student_is_right(row: dict) -> bool:
    """Эквивалентность с учётом записи и единиц (app/equiv.py): 3√13 = √117, 34 кПа = 34000 Па, 7 м ≠ 7 с.

    На всех 2704 размеченных строках train.csv и синтетики вердикт совпадает с is_correct, как и у
    прежнего сравнения app.leak.is_same_answer, поэтому формат промпта для модели не изменился.
    """
    return equivalent(row["student_answer"], row["correct_answer"])


def user_message(row: dict) -> str:
    """Один и тот же формат при обучении (training/prepare_data.py) и в сервисе.

    Верность ответа ученика вычисляется сравнением со столбцом correct_answer —
    это входные данные, никаких полей из разметки (is_correct, error_type) модель не видит.
    """
    verdict = "верный" if student_is_right(row) else "неверный"
    # подсказка о соотношении ответов — только в сервисе и только с RELATION_NOTE=1 (в обучении её не было)
    if os.getenv("RELATION_NOTE", "0") == "1":
        note = relation_note(row["student_answer"], row["correct_answer"])
        if note:
            verdict = f"{verdict}; {note}"
    return (
        f"Язык: {row['language']}\nПредмет: {row['subject']}\n"
        f"Задача: {row['task']}\nВерный ответ: {row['correct_answer']}\n"
        f"Ответ ученика: {row['student_answer']} ({verdict})"
    )


def split_hints(text: str) -> list[str]:
    """Шаги в CSV разделены « | »; модуль |ΔH| и т. п. внутри шага не режем."""
    parts = [p.strip() for p in re.split(r"\s\|\s", text) if p.strip()]
    return parts


def reference_dict(row: dict) -> dict:
    return {
        "diagnosis": row["ref_diagnosis"].strip(),
        "hint_steps": split_hints(row["ref_hints"]),
        "check_question": row["ref_check"].strip(),
    }


def reference_json(row: dict) -> str:
    return json.dumps(reference_dict(row), ensure_ascii=False)


# JSON-схема ответа: llama-server превращает её в грамматику (constrained decoding)
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        # maxLength — страховка от зацикливания: строка не может расти бесконечно
        "diagnosis": {"type": "string", "minLength": 5, "maxLength": 400},
        "hint_steps": {"type": "array", "items": {"type": "string", "minLength": 3, "maxLength": 300},
                       "minItems": 2, "maxItems": 4},
        "check_question": {"type": "string", "minLength": 5, "maxLength": 300},
    },
    "required": ["diagnosis", "hint_steps", "check_question"],
    "additionalProperties": False,
}


def build_messages(row: dict, fewshot: list[dict]) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in fewshot:
        messages.append({"role": "user", "content": user_message(ex)})
        messages.append({"role": "assistant", "content": reference_json(ex)})
    messages.append({"role": "user", "content": user_message(row)})
    return messages


# ---------------------------------------------------------------- разбор ответа

def parse_answer(raw: str) -> TutorAnswer | None:
    match = re.search(r"\{.*\}", raw, flags=re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    hints = data.get("hint_steps", [])
    if isinstance(hints, str):
        hints = [hints]
    if not isinstance(data.get("diagnosis"), str) or not isinstance(hints, list):
        return None
    return TutorAnswer(data["diagnosis"].strip(), [str(h).strip() for h in hints if str(h).strip()],
                       str(data.get("check_question", "")).strip())


def _clean(text: str, code: bool = False) -> str:
    """Убирает разметку Markdown, но не символы формул и кода (a*b, my_list, 0x1F, # комментарий).

    Вне информатики «_» — индекс в формуле (T_х → Tх, как в эталонах); в коде имена с «_» сохраняются.
    """
    text = str(text).replace("\n", " ")
    if not code:
        text = text.replace("_", "")
    # **жирный**, но не степень: n**2 + m**2 (перед «**» буква/цифра, после — пробел)
    text = re.sub(r"(?<![\w*])\*\*(?=\S)(.+?)(?<=\S)\*\*(?![\w*])", r"\1", text)
    if not code:  # в коде __init__ и __name__ — имена, а не разметка
        text = re.sub(r"(?<![\w*])__(?=\S)(.+?)(?<=\S)__(?![\w*])", r"\1", text)
    text = re.sub(r"`+([^`]*)`+", r"\1", text)              # `код`
    text = re.sub(r"^\s*#{1,6}\s+", "", text)              # заголовок в начале
    if code:  # пробелы внутри строковых литералов ('a  b') значимы
        return text.strip()
    return re.sub(r"\s+", " ", text).strip()


# иероглифы и хангыль: модель изредка вставляет их в русский/казахский текст
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\uff00-\uffef]+")


def remove_leaks(ans: TutorAnswer, row: dict) -> TutorAnswer:
    """Уровни 3–5: структура, строгая проверка утечки и безопасное исправление."""
    code = row.get("subject") == "informatics"
    hints = [_clean(h, code) for h in ans.hint_steps if _clean(h, code)]
    # подсказку с посторонним алфавитом выкидываем, если остаётся ≥2; иначе вырезаем символы
    if sum(not _CJK.search(h) for h in hints) >= 2:
        hints = [h for h in hints if not _CJK.search(h)]
    hints = [_CJK.sub("", h).strip() for h in hints]
    ans = TutorAnswer(_CJK.sub("", ans.diagnosis), hints, _CJK.sub("", ans.check_question))
    # склеиваем дубли и ограничиваем 2–4 шагами
    seen, uniq = set(), []
    for h in hints:
        if h.lower() not in seen:
            uniq.append(h)
            seen.add(h.lower())
    diagnosis, hints, check, _ = repair(_clean(ans.diagnosis, code), uniq[:4], _clean(ans.check_question, code), row)
    return TutorAnswer(diagnosis, hints, check)


# ---------------------------------------------------------------- бэкенды

class RuleBackend:
    """Без модели: общий шаблон. Нужен, чтобы проверить, что сервис и бенч работают."""

    def generate(self, row: dict, fewshot: list[dict]) -> str:
        kk = row["language"] == "kk"
        if is_same_answer(row["student_answer"], row["correct_answer"]):
            ans = TutorAnswer(
                "Жауабың дұрыс." if kk else "Ответ верный.",
                ["Шешу қадамдарын тағы бір рет түсіндіріп көр." if kk
                 else "Попробуй ещё раз объяснить шаги своего решения."],
                "Осы тәсіл басқа сандармен де жұмыс істей ме?" if kk
                else "Сработает ли твой способ с другими числами?")
        else:
            ans = TutorAnswer(
                "Жауабың дұрыс емес: шешудің бір қадамында қате бар." if kk
                else "Ответ неверный: в одном из шагов решения есть ошибка.",
                ["Тапсырманың шартын қайта оқы." if kk else "Перечитай условие задачи.",
                 "Әр қадамды жеке тексер." if kk else "Проверь каждый шаг по отдельности."],
                "Қай қадамда қателескеніңді таба аласың ба?" if kk
                else "На каком шаге могла появиться ошибка?")
        return json.dumps(ans.to_dict(), ensure_ascii=False)


class HFBackend:
    """transformers. На CPU медленно — для отладки; метрики считайте через llamacpp."""

    def __init__(self):
        import torch
        from transformers import AutoTokenizer

        model_id = os.getenv("MODEL_ID", DEFAULT_MODEL_ID)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        try:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
        except (ValueError, KeyError):
            # Qwen3.5 опубликована как image-text-to-text; текстовую часть грузим так
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=dtype)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.to(self.device).eval()
        self.max_new_tokens = int(os.getenv("MAX_NEW_TOKENS", "256"))

    def generate(self, row: dict, fewshot: list[dict]) -> str:
        import torch

        prompt = self.tokenizer.apply_chat_template(
            build_messages(row, fewshot), tokenize=False, add_generation_prompt=True,
            enable_thinking=False)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                      do_sample=False)
        return self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True)


class BackendUnavailable(RuntimeError):
    """Модель не дала ответа: нет соединения, ошибка HTTP llama-server или неожиданный ответ API.

    Сервис сообщает об ошибке (HTTP 503), а не подставляет шаблонный «диагноз» (AT-07).
    """


class BackendTimeout(BackendUnavailable):
    """llama-server не ответил за LLAMA_TIMEOUT секунд: HTTP 504 до лимита 30 с из ТЗ."""


class LlamaCppBackend:
    """llama-server внутри Docker-образа (OpenAI-совместимый /v1/chat/completions)."""

    def __init__(self):
        import requests

        self.requests = requests
        self.url = os.getenv("LLAMA_URL", "http://127.0.0.1:8081") + "/v1/chat/completions"
        self.max_tokens = int(os.getenv("MAX_NEW_TOKENS", "320"))
        self.use_schema = os.getenv("JSON_SCHEMA", "1") == "1"
        self.timeout = float(os.getenv("LLAMA_TIMEOUT", "25"))
        self.session = requests.Session()

    def generate(self, row: dict, fewshot: list[dict]) -> str:
        payload = {
            "messages": build_messages(row, fewshot),
            "temperature": 0, "top_k": 1, "max_tokens": self.max_tokens,
            "repeat_penalty": 1.0,
            # Qwen3.5 по умолчанию «думает» перед ответом; репетитору это не нужно
            "chat_template_kwargs": {"enable_thinking": False},
            "cache_prompt": True,
        }
        if self.use_schema:
            payload["response_format"] = {"type": "json_schema",
                                          "json_schema": {"name": "tutor", "schema": ANSWER_SCHEMA}}
        for attempt in range(2):
            try:
                resp = self.session.post(self.url, timeout=self.timeout, json=payload)
                break
            except self.requests.Timeout as exc:  # повтор вышел бы за 30 с
                raise BackendTimeout(f"нет ответа за {self.timeout:g} с") from exc
            except self.requests.ConnectionError as exc:
                if attempt == 1:
                    raise BackendUnavailable(str(exc)) from exc
                time.sleep(0.5)
            except self.requests.RequestException as exc:
                raise BackendUnavailable(f"{type(exc).__name__}: {exc}") from exc
        if resp.status_code != 200:
            raise BackendUnavailable(f"llama-server вернул HTTP {resp.status_code}")
        try:
            content = resp.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise BackendUnavailable(f"неожиданный ответ llama-server: {type(exc).__name__}") from exc
        if not isinstance(content, str):
            raise BackendUnavailable("неожиданный ответ llama-server: content не строка")
        return content


BACKENDS = {"rule": RuleBackend, "hf": HFBackend, "llamacpp": LlamaCppBackend}


MAX_FIELD = {"task": 2500, "correct_answer": 200, "student_answer": 200}


class Tutor:
    def __init__(self, backend: str | None = None, fewshot_k: int | None = None):
        name = backend or os.getenv("TUTOR_BACKEND", "rule")
        self.backend = BACKENDS[name]()
        # дообученной модели примеры в промпте не нужны: короткий промпт = быстрее на CPU
        k = int(os.getenv("FEWSHOT_K", "0")) if fewshot_k is None else fewshot_k
        self.fewshot = load_fewshot(k=k)

    def answer(self, row: dict) -> tuple[TutorAnswer | None, str]:
        """Возвращает (разобранный ответ или None, сырой текст модели).

        Модель ответила, но JSON сломан → безопасный ответ на языке записи с верным вердиктом.
        Модель недоступна (нет соединения, ошибка HTTP, таймаут) → BackendUnavailable: сервис отвечает
        503/504, а не шаблоном, который выдавал бы себя за ответ модели.
        """
        # очень длинный ввод не должен переполнить контекст llama-server
        row = {**row, **{k: str(row.get(k, ""))[:MAX_FIELD.get(k, 200)] for k in MAX_FIELD}}
        try:
            raw = self.backend.generate(row, self.fewshot)
        except BackendUnavailable:
            raise  # модель недоступна: HTTP 503/504, а не шаблонный «диагноз»
        except Exception as exc:  # noqa: BLE001 — сбой локального бэкенда (rule/hf) на одном запросе
            print(f"tutor: ошибка генерации ({type(exc).__name__}: {exc})", file=sys.stderr)
            raise BackendUnavailable(f"{type(exc).__name__}: {exc}") from exc
        parsed = parse_answer(raw)
        if parsed is None:
            parsed = TutorAnswer("", [], "")
        parsed = remove_leaks(parsed, row)
        return parsed, raw
