# Журнал внешней помощи

| Дата | Инструмент или источник | Что помог сделать | Что принято | Как проверено |
|---|---|---|---|---|
| — | ИИ-ассистент | настройка окружения: подбор версий пакетов, certifi для SSL к HuggingFace, CPU-колёса torch, совместимость API transformers | конфигурация зависимостей и запусков | `env_check.py`, `requirements-resolved.txt`, успешный прогон всех этапов |
| — | ИИ-ассистент | подготовка Docker: `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `requirements-docker.txt` | образ и compose-файлы для воспроизведения одной командой | сверка путей `COPY`, валидность compose, `reproduce.py` |
| — | ИИ-ассистент | добавлены обязательный интерфейс `classify/retrieve/localize` (`work/src/interface.py`) и демонстрационный ноутбук; этап `atlas` (полная матрица 5×5); checkpoint M1; синхронизация `configs/` с результатами; фикс `env_check` (skimage — optional) и баг `.get` в `make_figures` | перечисленные файлы | `unittest` (66 + 13 OK), прогон `pipeline.py atlas/m1`, round-trip checkpoint, `reproduce.compare` для `atlas_*` |
| — | ИИ-ассистент | методические правки: правило `cropped_object` (foreground-retention, §3.2) в матрице CNN и M9; разделение M3 на train-стенд (выбор ratio) и validation-eval (оценка); фигуры читают значения из JSON без хардкода; `reference_results.json` и все отчёты синхронизированы с артефактами | код `m0_perturbations.py`/`pipeline.py`, статьи и отчёты | `unittest` (66 OK), повторный прогон m3/m4/matrix/m9/atlas, `reproduce.py --only ...` — «ВСЁ СОВПАЛО» |

Существенная внешняя помощь ИИ — настройка окружения, Docker, обязательный интерфейс `classify/retrieve/localize`, полная матрица атласа 5×5, checkpoint M1 и согласование конфигов с результатами; исследовательские решения, гипотеза и выводы выполнены командой (Зверев Д. С., Александров Д. Д., см. `CONTRIBUTION.md`). Каждая принятая правка проверена тестами и повторным прогоном этапов. Токены и персональные данные сюда не попадают.
