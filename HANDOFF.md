# HANDOFF — как продолжить работу

Состояние проекта — в [PROGRESS.md](PROGRESS.md), сравнение экспериментов — в [EXPERIMENTS.md](EXPERIMENTS.md).

## Окружение (DGX Spark, aarch64)

| Что | Где |
| --- | --- |
| Python venv (torch 2.14.1+cu130, transformers 5.27.0, peft 0.22.0, kaggle 2.2.5) | `.venv/` (создан `uv`) |
| Базовая модель HF | `/home/alabala/hackathons/hf/Qwen3.5-0.8B` |
| Базовый GGUF организатора (извлечён из образа) | `/home/alabala/hackathons/models/base.gguf` (sha256 `c09b57af…`) |
| llama.cpp b13075, CPU-сборка aarch64 | `/home/alabala/hackathons/llama.cpp-b13075/build/bin/` |
| Локальный arm64-аналог базового образа | `ai-hackathon-base:arm64-local` (контекст: `/home/alabala/hackathons/base-arm64-ctx`) |
| Worktree исходного кода организатора (baseline) | `/home/alabala/hackathons/baseline-wt` (коммит `47ee88c`) |

**Ограничения:** обучение на GPU Spark НЕ разрешено (нет подтверждения организаторов) — только Kaggle.
amd64-эмуляции на Spark нет (binfmt не ставим — это изменение системы); amd64-замеры делает ноутбук Kaggle.

## Ключевые команды

```bash
.venv/bin/python -m training.prepare_data            # data/sft/{train,val_iid,val_topic,val_synth}.jsonl
.venv/bin/python -m pytest -q tests                   # автотесты
scripts/serve_llama.sh MODEL.gguf 8091 4 0-3          # локальный llama-server
.venv/bin/python scripts/eval_local.py --data data/sft/val_iid.jsonl --url http://127.0.0.1:8091 --out experiments/X/val_iid.json
scripts/kaggle_push.sh <kernel-slug> configs/a.json configs/b.json   # исходники → датасет Kaggle → запуск ноутбука
.venv/bin/kaggle kernels status kirichenkostanislav/<slug>
.venv/bin/kaggle kernels output kirichenkostanislav/<slug> -p runs/<slug>
docker build --build-arg BASE_IMAGE=ai-hackathon-base:arm64-local -t ai-tutor:dev-arm64 .
```

## Kaggle

* Аккаунт `kirichenkostanislav`, токен в `~/.kaggle/access_token` (не печатать).
* Исходники передаются приватным датасетом `kirichenkostanislav/ai-tutor-src` (архив коммита + файл `COMMIT`),
  пока нет push в GitHub; ноутбук сначала пробует `git clone`, потом датасет.
* Первый запуск (`ai-tutor-exp12`) ушёл на CPU без интернета → нужен подтверждённый телефон в Kaggle.

## Git

* `origin` = https://github.com/stanislavtvs/AI-Tutor.git (push пока без учётных данных), `upstream` = организаторы.
* Коммиты от `stanislavtvs <stanislavtvs@users.noreply.github.com>` (личный email в публичный репозиторий не пишем).
* Не коммитить: модели, чекпойнты, `.venv`, `logs/`, `data/sft/`.

## Ночной оркестратор

* Запущен отвязанно от Claude (`setsid nohup`, PPID 1), один экземпляр (flock `logs/orchestrator.lock`):
  `setsid nohup .venv/bin/python scripts/night_orchestrator.py --kernels ai-tutor-r16 ai-tutor-r64full >> logs/orchestrator.stdout 2>&1 < /dev/null &`
* Проверка: `pgrep -af night_orchestrator`, `tail logs/orchestrator.log`, раздел «Автожурнал» в PROGRESS.md,
  состояние `experiments/orchestrator_state.json` (повторный запуск продолжает с места остановки).
* Этапы: ждёт оба Kaggle-ноутбука (опрос раз в 5 мин) → скачивает и оценивает все GGUF → выбирает конфиг и
  квантование (`experiments/selection.json`) → коммит + push + запуск `ai-tutor-final` (`--final`, все данные; не позже
  10.12 18:00 UTC+5) → ждёт → `models/model.gguf` → Docker (arm64-аналог базы) в лимитах → официальный бенч на полном
  `check.csv` → `BENCH_REPORT.md` → коммит + push. Если финал упал/не успел — в образ идёт лучшая модель экспериментов.
* НЕ делает: релиз, отправку формы, изменение доступа к Kaggle-ноутбуку.

## Состояние на 10.12 06:50

Все этапы выполнены (см. PROGRESS.md). Финальная модель — `runs/ai-tutor-final/model.gguf` = `models/model.gguf`
(Q6_K, sha256 d7e6c1c8…). Q8_0 того же прогона: `runs/ai-tutor-final/runs/final/gguf/model-q8_0.gguf`
(на check chrF выше на 1–2 пункта, на amd64 медленнее на 9%) — запасной вариант, если владелец предпочтёт качество.
Образ `ai-tutor:final-arm64` собран локально. Оставшиеся действия — только владельца: доступ к Kaggle-ноутбуку,
релиз (RELEASE_NOTES.md), форма.
