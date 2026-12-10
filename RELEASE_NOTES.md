# Черновик релиза (создаёт владелец после подтверждения)

**Тег:** `v1.0` на коммите с BENCH_REPORT.md финальной модели.
**Название:** AI-Tutor v1.0 — Qwen3.5-0.8B LoRA r64, Q6_K

**Вложение:** `model.gguf` — 601 МБ (629741696 байт), sha256
`d7e6c1c8920081ba01d8098aadb79c8bb01be609ec787dac71b203c3392baa0c`.
* Локально: `models/model.gguf` или `runs/ai-tutor-final/model.gguf`.
* Это Output Kaggle-ноутбука `kirichenkostanislav/ai-tutor-final`.

**Текст релиза:**

> Офлайн ИИ-репетитор (математика, физика, химия, информатика; ru/kk) на дообученной Qwen3.5-0.8B.
> Скачайте `model.gguf` в `models/`, затем `make docker-build && make docker-run`.
> Официальный бенч на полном `data/check.csv` в контейнере: JSON 100%, утечки 0%, язык 100%, среднее время 6.4 с
> (подробно — BENCH_REPORT.md).
> Обучение воспроизводится ноутбуком `kaggle/ai-tutor-train.ipynb` (Kaggle, GPU T4 x2, Run All).

**Команда (после подтверждения владельца):**

```bash
gh release create v1.0 models/model.gguf --repo stanislavtvs/AI-Tutor \
  --title "AI-Tutor v1.0 — Qwen3.5-0.8B LoRA r64, Q6_K" --notes-file RELEASE_NOTES.md
```

Перед отправкой формы откройте доступ организаторам к Kaggle-ноутбуку `ai-tutor-final` и вставьте ссылку на
него в README.
