# Черновик релиза (создаёт владелец после подтверждения)

**Тег:** `v1.0` на последнем коммите `main` (после подготовки — документы поверх `07dd68e`). `BENCH_REPORT.md` снят
на `7dc1daa`; код сервиса, Dockerfile, промпт и бенч в `7dc1daa` и в `main` совпадают
(`git diff 7dc1daa main -- app docker Dockerfile prompts bench requirements.txt` пуст).
**Название:** AI-Tutor v1.0 — Qwen3.5-0.8B LoRA r64, Q6_K

**Вложение:** `model.gguf` — 601 МБ (629741696 байт), sha256
`d7e6c1c8920081ba01d8098aadb79c8bb01be609ec787dac71b203c3392baa0c`.
* Локально: `models/model.gguf` или `runs/ai-tutor-final/model.gguf`.
* Это Output Kaggle-ноутбука `kirichenkostanislav/ai-tutor-final`.

**Текст релиза** (он же — `RELEASE_v1.0.md`, передаётся в `--notes-file`):

> Офлайн ИИ-репетитор (математика, физика, химия, информатика; ru/kk) на дообученной Qwen3.5-0.8B.
> Скачайте `model.gguf` в `models/`, затем `make docker-build && make docker-run`.
> Официальный бенч на полном `data/check.csv` в контейнере (ARM64, 4 CPU, 8 ГБ): JSON 100%, утечки 0%, язык 100%,
> среднее время 6.38 с, p95 8.40 с (подробно — BENCH_REPORT.md). Сборка на amd64 с официальным базовым образом
> пока не проверена.
> Обучение воспроизводится ноутбуком `kaggle/ai-tutor-train.ipynb` (Kaggle, GPU T4 x2, Run All); финальный
> прогон — https://www.kaggle.com/code/kirichenkostanislav/ai-tutor-final.

**Команда (после подтверждения владельца):**

```bash
(cd models && sha256sum -c model.gguf.sha256)          # перед загрузкой
gh release create v1.0 models/model.gguf --repo stanislavtvs/AI-Tutor --target main \
  --title "AI-Tutor v1.0 — Qwen3.5-0.8B LoRA r64, Q6_K" --notes-file RELEASE_v1.0.md
```

После создания: скачайте ассет и сверьте sha256 с `d7e6c1c8…a0c`; затем на x86-64 —
`scripts/verify_amd64.sh https://github.com/stanislavtvs/AI-Tutor/releases/download/v1.0/model.gguf`.

Перед отправкой формы откройте доступ организаторам к Kaggle-ноутбуку `ai-tutor-final` (ссылка в README уже есть).
