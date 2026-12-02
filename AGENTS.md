# AGENTS.md

Руководство для ИИ-агентов и контрибьюторов по репозиторию Vision Lab — сквозного
исследовательского практикума по компьютерному зрению (Oxford-IIIT Pet, M0–M9).
Полное задание курса — в `ASSIGNMENT.md`; решение и отчёт — в `work/`.

## Структура

- `ASSIGNMENT.md`, `ASSIGNMENT.html` — канонический текст задания, M0–M9, критерии оценивания.
- `READINGS.md`, `COURSE_MAP.md`, `SOURCES.md` — литература, карта занятий, происхождение данных.
- `starter/` — инфраструктура: `make_manifest.py`, `baseline.py`, `env_check.py`, `protocol.py`,
  `smoke.py`, ноутбук `00_start.ipynb`, тесты `starter/tests/`.
- `templates/` — шаблоны карточек, предрегистрации, отчёта, рецензии.
- `work/` — решение:
  - `src/` — реализация этапов (`m0_*.py` … `m8_*.py`), `pipeline.py` (драйвер этапов),
    `interface.py` (`classify`/`retrieve`/`localize`), `train_utils.py`, `common.py`,
    `synth_pet.py`, `make_figures.py`.
  - `configs/M0..M9.json` — параметры запусков.
  - `manifests/` — `manifest.csv` и sidecar `manifest.json` с хешем.
  - `reports/` — паспорт данных, карточки M0–M9, две карточки статей, отчёт, рецензия.
  - `tests/test_stages.py`, `test_artifacts.py` — property-тесты учебных функций и сверки артефактов.
  - `results/` — таблицы, пообъектные `predictions.csv`, `atlas.csv`, JSON, `figures/`.
  - `data/` (не в git) — скачанный датасет.
- `reproduce.py` — воспроизведение одной командой со сверкой с `work/reports/reference_results.json`.
- `Dockerfile`, `docker-compose.yml`, `requirements-docker.txt` — контейнерный маршрут.

## Окружение

- Рекомендуемый Python — 3.12. На 3.15 могут отсутствовать колёса `opencv-python`/`scikit-image`
  (M3 и часть фигур тогда требуют отдельной среды или Colab).
- База (тесты инфраструктуры): `python -m pip install -r starter/requirements-base.txt`.
- Полная среда: `python -m pip install -r starter/requirements.txt`.

## Основные команды (из корня репозитория)

```bash
# Инфраструктурные тесты (без датасета/GPU)
python -m unittest discover -s starter/tests -v
# Property-тесты учебных функций (нужны только numpy, pillow, scikit-learn)
python -m unittest discover -s work/tests -v
# 2D-стенд M7/M8
python work/src/pipeline.py gen2d --gan-updates 100 --ddpm-updates 100
# Демо без скачивания (синтетика — не сравнивать с Pet)
python work/src/pipeline.py demo
```

Полный прогон на Pet (режим `compact` полноценен на 100 баллов):

```bash
python starter/make_manifest.py --data-root work/data/oxford-iiit-pet --mode compact --out work/manifests/manifest.csv
python work/src/pipeline.py m0 --data-root work/data/oxford-iiit-pet
# ... m1..m4, clip, m5, matrix, atlas, m9, gen2d, make_figures
```

Воспроизведение одной командой (зависимости, данные, все этапы, сверка с эталоном):

```bash
python reproduce.py --install          # флаги: --skip-data, --only m2 m3, --strict, --skip-compare
```

Docker:

```bash
docker build -t vision-lab .
docker run --rm -v "$PWD/out:/app/work/results" vision-lab
# или
docker compose run --rm vision-lab
```

## Правила работы

- Проверять изменения тестами: обе группы `unittest` должны проходить (`OK`).
- Данные, checkpoints и кэши не коммитить (см. `.gitignore`). CSV/JSON/небольшие рисунки в
  `work/results/` отслеживаются.
- Test-сплит открывается только после предрегистрации M9; настройки выбираются по validation.
- Учебные функции «своими руками» должны иметь тест на простом массиве, а не только сравнение с
  библиотекой.
- Существенную внешнюю/ИИ-помощь фиксировать в `work/reports/AI_LOG.md`.
- Метрики и бюджет в `configs/`, отчётах и `results/` держать согласованными; при расхождении —
  пояснять источник (например, разброс обучения между прогонами).

## Что проверять перед сдачей

- `work/reports/SUBMISSION_CHECKLIST.md` заполнен; `reference_results.json` соответствует
  актуальным артефактам.
- Обе группы тестов проходят; `reproduce.py` завершается «ВСЁ СОВПАЛО» (в пределах допусков).
- Внешняя рецензия (Часть B в `work/reports/REVIEW.md`) заполнена независимым проверяющим.
