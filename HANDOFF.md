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
