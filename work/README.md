# Рабочая область проекта

Здесь лежит решение этапов M0–M9: собственные функции, модели, тесты и карточки. Полное задание — в корне репозитория. Проект выполнен в паре — Зверев Данила Сергеевич и Александров Данила Дмитриевич; распределение этапов и ролей — в `reports/CONTRIBUTION.md`.

## Воспроизведение одной командой

Второй участник из чистого клона, из корня репозитория:

```bash
python reproduce.py --install
```

Скрипт сам проверяет и доустанавливает зависимости, качает датасет (если его нет), собирает
manifest, прогоняет baseline и все этапы M0–M9, строит фигуры и сверяет ключевые числа с
эталоном `work/reports/reference_results.json`. В конце печатает таблицу «воспроизведено vs
эталон» и пишет `work/results/reproduction_report.json`. Флаги:

- `--skip-data` — данные уже скачаны;
- `--only baseline m2 m0` — выполнить только часть шагов;
- `--strict` — код возврата 1, если хоть одно число вышло за допуск;
- `--skip-compare` — только прогнать, без сверки.

Допуски: manifest и его хеш — точные (детерминированы), baseline/HOG/CLIP/M3/IoU/покрытие —
узкие, обучаемые CNN-метрики и эффект M9 — широкие (разброс обучения между машинами).
Побитовой идентичности на другом железе не обещаем.

### Docker

Если не хочется ставить окружение локально, есть образ (корень репозитория):

```bash
docker build -t vision-lab .
docker run --rm -v "$PWD/out/results:/app/work/results" \
    -v vision-lab-pet:/app/work/data -v vision-lab-models:/app/.cache vision-lab
```

Контейнер сам скачает данные и веса и выполнит `python reproduce.py`. Через compose:
`docker compose run --rm vision-lab`.

## Что где лежит

- `src/` — реализация этапов. Один файл на тему:
  - `interface.py` — обязательный интерфейс `classify(image)`, `retrieve(image, k=5)`, `localize(image)`; каждая функция возвращает метод и ограничения.
  - `common.py` — чтение manifest, хеши, `subset_hash`.
  - `m0_dataset.py` — Dataset по строкам manifest, trimap → бинарная маска.
  - `m0_perturbations.py` — пять семейств воздействий (§3.2), детерминированный seed, замена/стирание фона.
  - `m1_conv.py` — своя кросс-корреляция, CNN, цикл обучения, тест эквивариантности.
  - `m2_hog.py` — Собель, HOG-lite, линейная проба, Canny-обёртка.
  - `m3_geometry.py` — геометрические пары, SIFT-матчинг, ratio test, RANSAC, метрики по H_gt.
  - `m4_contrastive.py` — NT-Xent/InfoNCE, аугментации пар, macro precision@5, диагностика коллапса.
  - `m5_localization.py` — IoU, NMS, AP@0.5, маски/рамки, эквивариантность.
  - `m6_attention.py` — attention, patchify, перестановки, дистилляция, STFT.
  - `m7_generative.py` — KL/VAE-лосс, VAE, PCA, GAN-шаг, покрытие мод.
  - `m8_diffusion.py` — прямой/обратный DDPM, моменты, сеть epsilon, радиальный спектр.
  - `train_utils.py` — seed, батчи, метрики, время инференса.
  - `synth_pet.py` — синтетический набор в раскладке Pet (для проверки конвейера без скачивания).
  - `check_artifacts.py` — сверка JSON/CSV/config без обучения.
  - `pipeline.py` — драйвер этапов M0/M1/M2/M3/M4/M5/M6/M9, атлас и 2D-стенд M7/M8, полное демо.
- `configs/` — параметры запусков `M0..M9.json` (бюджеты: M1/M4 — 10 эпох, VAE — 15 эпох, GAN — 500 обновлений, DDPM — 1000, M9 — 40 эпох × 6 запусков).
- `notebooks/` — ноутбуки этапов. `interface_demo.ipynb` запускает `classify/retrieve/localize`.
- `manifests/` — `manifest.csv` и `manifest.json` (sidecar с хешем).
- `reports/` — паспорт данных, карточки экспериментов M0–M8, предрегистрация M9, две карточки статей, журнал ИИ, рецензия, отчёт.
- `tests/` — `test_stages.py`, `test_artifacts.py`: проверки свойств учебных функций и артефактов (запускаются без датасета).
- `results/` — небольшие таблицы, предсказания, `atlas.csv`, `time_log.csv`, `interface_smoke.json` (сохранённый пример ответа интерфейса). Зафиксированные версии окружения — в корневом `requirements-resolved.txt`.

## Быстрая проверка (без датасета и без GPU)

Из корня репозитория:

```bash
python -m unittest discover -s starter/tests -v      # инфраструктура, 23 теста
python -m unittest discover -s work/tests -v         # свойства учебных функций, 83 теста
python work/src/pipeline.py gen2d --gan-updates 500 --ddpm-updates 1000  # 2D-стенд M7/M8
python work/src/check_artifacts.py                   # сверка JSON/CSV/config без обучения
```

Только `numpy`, `pillow`, `scikit-learn` нужны для большинства тестов; torch — для `pipeline.py`
(3 теста в `work/tests` импортируют torch/cv2 и требуют полного окружения). Статус последней
сверки артефактов — `work/results/artifact_check.json`.

## Полный запуск на Pet

```bash
# 1. Данные и manifest (compact — основной протокол)
python starter/make_manifest.py --data-root work/data/oxford-iiit-pet \
    --mode compact --out work/manifests/manifest.csv

# 2. Этапы (на реальном наборе, CPU)
python work/src/pipeline.py m0     --data-root work/data/oxford-iiit-pet
python work/src/pipeline.py m1     --data-root work/data/oxford-iiit-pet   # CNN, 2 режима
python work/src/pipeline.py m2     --data-root work/data/oxford-iiit-pet   # HOG-lite
python work/src/pipeline.py m3     --data-root work/data/oxford-iiit-pet   # SIFT/геометрия
python work/src/pipeline.py m4     --data-root work/data/oxford-iiit-pet   # контрастивный
python work/src/pipeline.py clip   --data-root work/data/oxford-iiit-pet   # CLIP zero-shot
python work/src/pipeline.py m5     --data-root work/data/oxford-iiit-pet   # LR-ASPP
python work/src/pipeline.py m6                                                   # attention
python work/src/pipeline.py matrix --data-root work/data/oxford-iiit-pet   # 5 воздействий (CNN)
python work/src/pipeline.py atlas  --data-root work/data/oxford-iiit-pet   # 5 представлений × 5 воздействий
python work/src/pipeline.py m9     --data-root work/data/oxford-iiit-pet   # 3 seed, post-test exploratory
python work/src/pipeline.py gen2d  --gan-updates 500 --ddpm-updates 1000   # GAN/DDPM
python work/src/make_figures.py    --data-root work/data/oxford-iiit-pet   # все панели/кривые
python work/src/pipeline.py smoke  --data-root work/data/oxford-iiit-pet   # интерфейс → JSON
python work/src/check_artifacts.py                                             # финальная сверка
```

Результаты уже посчитаны и лежат в `work/results/` (см. `atlas.csv`, `M*/`). Визуальные
артефакты — в `work/results/figures/`: `m1_curves`, `m2_sobel_canny`, `m3_matches`,
`m4_clip_heatmap`, `m5_panels`, `m5_equivariance`, `m6_stft`, `m7_reconstruction`,
`m7_prior_samples`, `m7_interpolations`, `m7m8_gen2d_scatter`, `m8_spectra`, `m8_ddpm_trajectories`,
`atlas_representations`, `atlas_matrix` (5×5 на matched n=20), `robustness_matrix`, `m9_effects`.
CLIP читается из локального кэша (`local_files_only`), потому что SSL к HuggingFace на этой машине
нестабилен; веса предварительно скачиваются `huggingface_hub`.

## Фактические результаты (compact, validation)

| Представление | balanced accuracy | примечание |
|---|---|---|
| constant / pixels16 | 0.25 / 0.35 | контроль и baseline |
| HOG-lite | 0.475 | признак 1764 |
| supervised CNN | 0.225 | 10 эпох, уровень константы (overfit-8 = 1.0) |
| contrastive CNN | 0.375 (поиск 0.290) | медиана 7 seed, коллапса нет |
| CLIP zero-shot | 0.95 val / 0.975 test | шаблон по validation; поиск 0.86 / 0.8475 |

Локализация LR-ASPP: foreground IoU 0.910 val / 0.925 test, AP@0.5 0.945 val (baseline 0.27).
Геометрия SIFT (validation-eval, ratio=0.6 выбран на train-стенде): inliers 0.56 → 0.997 → 1.0
(nearest → ratio → ratio+RANSAC). M9 (post-test corrective/exploratory; seeds 17/29/43, по 40
эпох, 6 запусков, общий eligible-набор 75 из 80): эффект сдвиг-аугментации −3.57 п.п., 95% CI
[−6.88, −0.65]; на clean −4.05 п.п., CI [−7.73, −0.05]; на полном test (чувствительность)
−2.92 п.п., CI [−6.04, +0.21]; знаки по seeds не согласованы. Текущие данные противоречат
практической гипотезе, но вывод exploratory, не confirmatory. Полная матрица 5 представлений × 5
воздействий — `work/results/matrix/atlas_robustness.json` и `atlas_representations.csv` (широкие
таблицы, n=40); тепловая карта `atlas_matrix.png` — на общем CLIP-matched подмножестве (5 фото на
класс, n=20, `matrix/atlas_clip_matched.json`) для всех методов; wide и matched значения не
смешивать.

## Демонстрационный прогон без скачивания

```bash
python work/src/pipeline.py demo
```

Строит синтетический набор в `work/data/synthetic-pet`, гоняет M0/M1/M2/M4 и 2D-стенд. Это проверка связности кода, **не** результат на Pet: числа на искусственных признаках не сравнивать с настоящими.

## Проверки и допущения

- Все учебные функции проверены на простых массивах (`work/tests/`), а не только сравнением с библиотекой.
- Воздействия детерминированы: seed считается из `image_id`, вида и уровня, повтор даёт те же варианты.
- `source_id == image_id`; один `source_id` — одно независимое фото; при сериях близких кадров нужен cluster bootstrap.
- Test не трогается до фиксации протокола M9; фактический анализ M9 выполнен как post-test corrective/exploratory и помечен так в `M9/final_report.json` и отчёте.

## Ограничения среды

На машине с Python 3.15 без колёс `opencv-python`/`scikit-image` части M3 (SIFT/RANSAC/Canny) импортируют `cv2` лениво и требуют установки OpenCV; без него запускайте M3 в отдельной среде или Colab. `numpy`, Pillow, scikit-learn и torch здесь работают. Зафиксированные версии окружения — `requirements-resolved.txt`.
