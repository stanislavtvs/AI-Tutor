"""HTTP-сервис репетитора: POST /tutor.

Запуск: uvicorn app.server:app --host 0.0.0.0 --port 8000

/health отвечает 200 только когда модель действительно доступна: для бэкенда llamacpp llama-server
отвечает и загрузил MODEL_PATH (AT-07); после любого сбоя путь модели проверяется заново.
Если модель не ответила, /tutor возвращает 503 (504 — таймаут), а не шаблонный ответ.
"""

import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.tutor import BackendTimeout, BackendUnavailable, Tutor

app = FastAPI(title="AI Tutor")
tutor = Tutor()
_ready_model: str | None = None


class TutorRequest(BaseModel):
    id: str | int | None = None
    subject: str
    language: str
    task: str
    correct_answer: str
    student_answer: str


def _backend_status() -> tuple[bool, str]:
    """(готов ли бэкенд, путь загруженной модели или причина)."""
    global _ready_model
    if os.getenv("TUTOR_BACKEND", "rule") != "llamacpp":
        return True, os.getenv("TUTOR_BACKEND", "rule")
    import requests

    base = os.getenv("LLAMA_URL", "http://127.0.0.1:8081")
    try:
        if requests.get(base + "/health", timeout=2).status_code != 200:
            _ready_model = None  # llama-server мог перезапуститься с другой моделью
            return False, "llama-server не готов"
        if _ready_model is None:
            props = requests.get(base + "/props", timeout=2)
            if props.status_code != 200:  # путь из ответа с ошибкой не подтверждает загрузку модели
                return False, f"llama-server /props: HTTP {props.status_code}"
            path = props.json().get("model_path", "")
            expected = os.getenv("MODEL_PATH", "")
            if expected and path != expected:
                return False, f"загружена {path}, ожидалась {expected}"
            _ready_model = path
        return True, _ready_model
    except (requests.RequestException, ValueError, AttributeError) as exc:
        _ready_model = None
        return False, f"llama-server недоступен: {type(exc).__name__}"


@app.get("/health")
def health():
    ok, info = _backend_status()
    if not ok:
        raise HTTPException(status_code=503, detail=info)
    return {"status": "ok", "model": info}


@app.post("/tutor")
def answer(req: TutorRequest):
    try:
        parsed, _ = tutor.answer(req.model_dump())
    except BackendTimeout as exc:
        raise HTTPException(status_code=504, detail=f"модель не ответила вовремя: {exc}") from exc
    except BackendUnavailable as exc:
        raise HTTPException(status_code=503, detail=f"модель недоступна: {exc}") from exc
    if parsed is None:
        # формат сломан: возвращаем пустой ответ, проверка засчитает 0
        return {"diagnosis": "", "hint_steps": [], "check_question": ""}
    return parsed.to_dict()
