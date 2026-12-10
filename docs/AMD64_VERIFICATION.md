# Проверка официального amd64-образа на отдельном x86-64 компьютере

Жюри собирает и запускает образ на x86-64 из официального базового образа
`ghcr.io/pavlentiyys/ai-hackathon-base:latest` (linux/amd64). Команда проверяла образ на ARM64 (DGX Spark) с
ARM-аналогом базового образа; amd64-образ на Spark не запускается (`exec format error`, аудит AT-02). Эта
инструкция закрывает пробел: всё делается одним скриптом за 15–25 минут.

## Что нужно

* x86-64 компьютер или ВМ с Linux, 4+ ядра, 10+ ГБ RAM, ~6 ГБ диска, Docker 24+ (без sudo — пользователь
  в группе `docker`), `git`, `curl`, `python3`, `bc`.
* Доступ в интернет только для сборки (скачать базовый образ, pip-пакеты, модель). Сама проверка работы
  сервиса идёт без сети.

## Шаги

```bash
git clone https://github.com/stanislavtvs/AI-Tutor.git && cd AI-Tutor
git checkout <проверяемый коммит или тег релиза>

# модель: из релиза (ссылка на ассет model.gguf) либо скопировать файл в models/model.gguf
scripts/verify_amd64.sh https://github.com/stanislavtvs/AI-Tutor/releases/download/<тег>/model.gguf
```

Скрипт `scripts/verify_amd64.sh`:

1. Проверяет SHA-256 `models/model.gguf` по `models/model.gguf.sha256`. Это хеш Output Kaggle-ноутбука
   `ai-tutor-final`: `d7e6c1c8920081ba01d8098aadb79c8bb01be609ec787dac71b203c3392baa0c`.
2. Скачивает официальный базовый образ (`--platform linux/amd64`), записывает его digest и собирает образ
   командой из README (`docker build`).
3. Проверяет архитектуру `amd64` и размер не больше 10 ГБ.
4. Запускает образ **официальной командой жюри** (`--cpuset-cpus=0-3 --cpus=4 --memory=8g --memory-swap=8g
   --read-only --tmpfs /tmp:size=512m`) во внутренней docker-сети без выхода наружу (аналог `evalnet`).
   Сервис должен стать готовым за 60 с. Скрипт обращается к `/tutor` из второго контейнера этой сети.
5. Запускает `scripts/verify_offline.sh`. Он проверяет:
   * `--network none`, только `lo`, блокировку исходящих TCP и DNS;
   * SHA-256 модели внутри контейнера и путь `/props.model_path`;
   * полный официальный бенч на `data/check.csv` изнутри контейнера.

Результаты сохраняются в `experiments/amd64_check/`: `amd64.log`, `build.log`, `checks.log` и
`BENCH_REPORT_offline.md`. Корневой `BENCH_REPORT.md` скрипт не меняет.

## Критерии прохождения

| Проверка | Ожидается |
| --- | --- |
| SHA-256 модели на диске и в контейнере | `d7e6c1c8…a0c` |
| Архитектура и размер образа | `amd64`, ≤ 10 ГБ (ожидаемо ≈ 1,7 ГБ) |
| Готовность | ≤ 60 с (на ARM — 2 с) |
| `/props.model_path` | `/srv/tutor/models/model.gguf` |
| Бенч: JSON / утечки / язык | 100 % / 0 % / 100 % |
| Среднее время ответа | ≤ 10 с. Ориентир: Kaggle x86-64, 4 потока — 7,5 с для Q6_K |

Если среднее время на конкретном CPU выше 10 с, сравните с Kaggle-замером (`runs/ai-tutor-final/results.json`):
скорость зависит от процессора. Сборка с другим базовым образом (`--build-arg BASE_IMAGE=...`) — не
официальная проверка.

## Если что-то не прошло

* `сервис не готов за 60 с` — см. `docker logs` в `amd64.log`. Начиная с ветки `audit-remediation`
  entrypoint явно пишет причину: нет модели, не совпал SHA-256 или llama-server не загрузил файл. Раньше
  сервис стартовал бы и отвечал шаблоном.
* `SHA-256 модели не совпадает` — скачан не тот файл. Модель есть в Output ноутбука
  `kirichenkostanislav/ai-tutor-final` и в релизе.

## Результат для релиза v1.0

10.12.2026 проверка выполнена в GitHub Actions на стандартном раннере `ubuntu-24.04` (x64):
[запуск 48605402295](https://github.com/stanislavtvs/AI-Tutor/actions/runs/48605402295), workflow `.github/workflows/amd64-verify.yml` в ветке `ci/amd64-verification`.
Код — тег `v1.0` (`1bb5fdf`), модель — ассет релиза, `scripts/verify_amd64.sh` без изменений.

* SHA-256 модели из релиза до запуска и внутри контейнера: `d7e6c1c8…a0c`; работает дообученная модель, не базовая.
* Образ собран FROM `ghcr.io/pavlentiyys/ai-hackathon-base:latest`, архитектура amd64, размер ≤ 10 ГБ.
* Команда жюри во внутренней сети без интернета, 4 CPU / 8 ГБ / read-only: готов за 2,6 с, `POST /tutor` из второго
  контейнера — ответ нужного формата.
* `--network none`: только `lo`, исходящие соединения и DNS заблокированы; готов за 2,4 с.
* Полный бенч `data/check.csv`: JSON 100%, утечки 0%, язык 100%, среднее 4,07 с, p95 5,36 с.

Лог, digest базового образа, отчёт бенча и замер памяти — в артефакте `amd64-verification-48605402295` (до 10.03.2027).
