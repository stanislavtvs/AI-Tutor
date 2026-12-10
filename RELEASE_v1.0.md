Офлайн ИИ-репетитор (математика, физика, химия, информатика; ru/kk) на дообученной Qwen3.5-0.8B.

**Вложение:** `model.gguf` — Qwen3.5-0.8B, LoRA r64, Q6_K, 601 МБ (629741696 байт), sha256
`d7e6c1c8920081ba01d8098aadb79c8bb01be609ec787dac71b203c3392baa0c`. Это Output финального Kaggle-ноутбука
https://www.kaggle.com/code/kirichenkostanislav/ai-tutor-final.

**Запуск:** скачайте `model.gguf` в `models/`, затем `make docker-build && make docker-run`.

**Бенч** на полном `data/check.csv` в контейнере (ARM64, 4 CPU, 8 ГБ, без сети): JSON 100%, утечки 0%, язык 100%,
среднее время 6.38 с, p95 8.40 с — `BENCH_REPORT.md`. Сборка на amd64 с официальным базовым образом пока не
проверена.

**Обучение** воспроизводится ноутбуком `kaggle/ai-tutor-train.ipynb` (Kaggle, GPU T4 x2, Run All).
