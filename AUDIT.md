# Карта для независимого технического аудита

Правила для агента-аудитора — в [`AGENTS.md`](AGENTS.md). Здесь перечислено, что утверждает команда, где лежат
доказательства и как проверить каждое утверждение.

## Зафиксированная конфигурация

| | |
| --- | --- |
| Код финальной модели | коммит `126ce4a` — с него Kaggle `ai-tutor-final` обучил модель. Строка `Q8_0` в сообщении коммита — предварительное значение; квант выбирался в самом прогоне, см. п. 7 |
| Конфиг | `configs/final.json`: LoRA r64/α64, lr 1e-4, 3 эпохи, синтетика, `final_quant: auto` |
| Ноутбук | `kaggle/ai-tutor-train.ipynb` (= Kaggle `kirichenkostanislav/ai-tutor-final`, `REPO_REF=126ce4a…`) |
| Модель | `models/model.gguf` = `runs/ai-tutor-final/model.gguf`, Q6_K, 629 741 696 байт, sha256 `d7e6c1c8920081ba01d8098aadb79c8bb01be609ec787dac71b203c3392baa0c` |
| Образ | `ai-tutor:final-arm64` (локально, Spark), собран из этого репозитория на `ai-hackathon-base:arm64-local` |
| Все артефакты | `artifacts_manifest.json` (sha256 и размеры); резервная копия жёсткими ссылками — `/home/alabala/hackathons/artifacts-final-2026-12-10/`; локальный git-тег `audit-baseline-2026-12-10` |

## Утверждения и как их проверить

| # | Утверждение | Доказательство | Проверка |
| --- | --- | --- | --- |
| 1 | Внутри решения только дообученная Qwen3.5-0.8B; второй LLM нет | `Dockerfile`, `docker/entrypoint.sh`, `app/` (бэкенд `llamacpp` → локальный llama-server) | `grep -rn "http\|requests" app/`: только `LLAMA_URL=127.0.0.1:8081`. `docker run --rm --entrypoint sh ai-tutor:final-arm64 -c 'find / -name "*.gguf" 2>/dev/null'` |
| 2 | Решение работает без сети | `experiments/offline_check/checks.log`, `BENCH_REPORT_offline.md` | `scripts/verify_offline.sh`: `--network none`, в контейнере только `lo`, исходящие TCP и DNS блокируются, полный бенч из контейнера. Результат 10.12: JSON 100%, утечки 0%, язык 100%; ответы совпали с официальным прогоном 100/100 (greedy) |
| 3 | В контейнере дообученная модель, а не базовая | цепочка sha256 (см. ниже) | `scripts/verify_offline.sh`: sha256 внутри контейнера = Kaggle; ≠ `/opt/models/base.gguf`; `/props.model_path`; лог entrypoint без «базовую модель» |
| 4 | Обучение только в Kaggle (2× T4) | `runs/ai-tutor-final/results.json` (`env.gpus`, `git_commit`), `logs/kaggle/*/`, ноутбук | `python -c "import json;print(json.load(open('runs/ai-tutor-final/results.json'))['env'])"` |
| 5 | `data/check.csv` не используется для обучения | `training/prepare_data.py:135`: падает при пересечении задач; генераторы `training/synth/` не читают check.csv | `grep -rn "check" training/ kaggle/pipeline.py`; `python -m training.prepare_data --final --out /tmp/x` |
| 6 | `BENCH_REPORT.md` сгенерирован, вручную не правился | создан `bench/run_bench.py` на чистом дереве (`Коммит f024d1c` без пометки о правках) | повторить: `scripts/verify_offline.sh` — метрики качества должны совпасть, время зависит от CPU |
| 7 | Квант Q6_K выбран по правилу, заданному до замеров | `scripts/night_orchestrator.py::choose` (кандидаты по валидации), `kaggle/pipeline.py::pick_fastest` (amd64 ток/с, порог +5%), `runs/ai-tutor-final/results.json` → `cpu_val_topic_*`, `model_gguf` | в логе Kaggle: `amd64 tok/s by quant: {'Q8_0': 15.83, 'Q6_K': 17.25, 'Q5_K_M': 16.75}` |
| 8 | Конфигурация выбрана по валидации, не по check.csv | `experiments/selection.json`, `SPLIT_W` в оркестраторе (val_iid/val_topic/val_synth) | `python -c "import sys;sys.path.insert(0,'scripts');import night_orchestrator as n;print(n.choose(['exp1_lora_r16','exp3_lora_r16_synth','exp2_lora_r64','exp4_full'])['best'])"` |
| 9 | JSON ровно из 3 полей, 2–4 шага; ответ не утекает; язык записи | `app/tutor.py` (`ANSWER_SCHEMA`), `app/guard.py`, `tests/` | `pytest -q tests`; бенч: JSON 100%, утечки 0%, язык 100% |
| 10 | Лимиты: загрузка ≤ 60 с, среднее ≤ 10 с, 8 ГБ / 4 CPU, read-only | `BENCH_REPORT.md`, `experiments/offline_check/checks.log`, `runs/ai-tutor-final/results.json` (amd64) | `scripts/verify_offline.sh` |
| 11 | Метрики экспериментов получены реальными прогонами | `experiments/<run>/<quant>/<split>.json` (ответы модели по каждой записи), `EXPERIMENTS_TABLE.md` | `python scripts/eval_kaggle_run.py --kernel ai-tutor-r16 --splits val_iid` пропустит готовое; для повтора удалите копию результатов в worktree |

Цепочка sha256 финальной модели:
1. Ноутбук пишет `model_gguf.sha256` в `runs/ai-tutor-final/results.json` и файл `model.gguf.sha256`.
2. Этот sha256 совпадает с `runs/ai-tutor-final/model.gguf`, с `models/model.gguf`, с файлом в образе (`checks.log`)
   и со строкой «SHA-256 модели» в `BENCH_REPORT.md`.

Проверка: `python scripts/make_manifest.py --verify`. Она также сверяет все GGUF из `runs/` с sha256, которые
записал сам Kaggle.

## Известные ограничения и отклонения (раскрыты заранее)

* **Образ проверен на arm64-аналоге базового образа.**
  * На Spark (ARM64) нет эмуляции amd64, поэтому `ghcr.io/pavlentiyys/ai-hackathon-base` не запускается.
  * Образ собран на `ai-hackathon-base:arm64-local`: тот же llama.cpp b13075, Python, зависимости.
  * `Dockerfile` по умолчанию берёт официальный образ.
  * amd64-часть (llama.cpp b13075 + эта модель) проверена в Kaggle: `cpu_*` в `results.json`.
  * Сборку на официальном образе стоит повторить на amd64.
* **Скорость.** Локальные цифры получены на ARM и не равны amd64. На медленном Xeon Kaggle (2.2 ГГц, 4 потока)
  среднее 7.5 с, p95 ≈ 11 с при лимите среднего 10 с.
* **Ошибка замера, найдена и исправлена в `e846da9`.** В ранних Kaggle-прогонах `ai-tutor-r16` и
  `ai-tutor-r64full` замер amd64 второго конфига шёл на модели первого: при `shell=True` llama-server не
  останавливался.
  * На выбор это не влияет: выбор шёл по локальной оценке, где модель сверяется через `/props`.
  * Финальный прогон включает исправление: у каждого кванта своё `load_s`, равное 2.0.
* **Шаблонные эталоны.** На знакомых темах chrF ≈ 99, на полностью новых — 19–24 (до финала, `val_topic`). В финал
  отложенные темы тоже вошли, поэтому `val_*` финальной модели — не валидация.
* **Повторный Run All** даёт модель того же качества, но не бит-в-бит: CUDA недетерминирована.
* **Казахский язык в синтетике** не вычитан носителем.
* В базовом образе есть `/opt/models/base.gguf`. Он используется только при отсутствии `models/model.gguf`, с
  явным сообщением в логе; в финальном образе не используется (п. 3).
* `runs/fake/...` — символьная ссылка на базовую модель для замера `exp0_base`, не артефакт обучения.
* `app/tutor.py::HFBackend` (transformers) — бэкенд для разработки. В образе включён `TUTOR_BACKEND=llamacpp`.
* Ранние неудачные прогоны (OOM на T4, переполнение диска Kaggle, отсутствие GPU) и их исправления описаны в
  `PROGRESS.md` и `EXPERIMENTS.md`.

## Что не входит в аудит без согласия владельца

* Новое обучение.
* Изменение модели или результатов.
* Push, теги, релиз, отправка формы.
