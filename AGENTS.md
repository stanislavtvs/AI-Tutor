# Инструкция для ИИ-агентов (Codex и др.): независимый технический аудит

Этот репозиторий — сданное на хакатон «AI for Education» решение: офлайн ИИ-репетитор на дообученной
Qwen3.5-0.8B. Задача агента — **проверить**, а не улучшать. Что и как проверять, описано в [`AUDIT.md`](AUDIT.md).

## Жёсткие ограничения

* **Не изменять финальную модель и результаты.** Сюда относятся:
  * `models/model.gguf`, всё в `runs/`, `experiments/`, `reports/`;
  * `BENCH_REPORT.md`, `EXPERIMENTS_TABLE.md`, `artifacts_manifest.json`, `configs/final.json`.

  Файлы GGUF защищены от записи. Не снимать защиту, не перезаписывать, не удалять.
* **Не выполнять `git clean`, `git reset --hard`, `git checkout -- .`, `rm -rf runs models`.** GGUF и Output
  Kaggle не хранятся в git: удаление необратимо.
* **Не запускать обучение** (Kaggle, `training/train_sft.py`, `scripts/kaggle_push.sh`,
  `scripts/night_orchestrator.py`) без явного запроса владельца.
* **Не делать push, теги, релизы и не отправлять форму хакатона.** Это делает только владелец.
* **Не использовать `data/check.csv` для обучения или подбора чего-либо.** Только для оценки.
* **Не публиковать секреты**: `~/.kaggle`, ключи SSH, токены. Не использовать sudo. Не трогать чужие контейнеры
  и системные настройки.
* `make bench` / `bench.run_bench` перезаписывают `BENCH_REPORT.md` и добавляют файл в `reports/`. Если нужен
  прогон, запускайте его в копии репозитория (`git worktree add ../audit-wt HEAD` или
  `git archive HEAD | tar -x -C /tmp/x`) либо через `scripts/verify_offline.sh`: он пишет только в
  `experiments/offline_check/`.

## Окружение

```bash
python3 -m venv .venv-audit && . .venv-audit/bin/activate
pip install -r requirements-audit.txt
python -m pytest -q tests                       # 46 тестов, без модели и без сети
python scripts/make_manifest.py --verify        # sha256 артефактов и сверка с results.json из Kaggle
```

Для проверок с моделью нужен Docker и собранный образ `ai-tutor:final-arm64` (Spark, ARM64). Либо
`docker build -t ai-tutor:audit .` на amd64 с официальным базовым образом и `models/model.gguf`.

## Результат аудита

Пишите в `audit/AUDIT_REPORT.md`: что проверено, как (команды), что подтверждено, что нет, найденные проблемы с
путями `file:line`. Исправления не коммитить — предлагать их в отчёте.
