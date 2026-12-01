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
  - `pipeline.py` — драйвер этапов M0/M1/M2/M3/M4/M5/M6/M9, атлас и 2D-стенд M7/M8, полное демо.
- `configs/` — параметры запусков `M0..M9.json`.
- `notebooks/` — ноутбуки этапов. `interface_demo.ipynb` запускает `classify/retrieve/localize`.
- `manifests/` — `manifest.csv` и `manifest.json` (sidecar с хешем).
- `reports/` — паспорт данных, карточки экспериментов M0–M8, предрегистрация M9, две карточки статей, журнал ИИ, рецензия, отчёт.
- `tests/` — `test_stages.py`: проверки свойств учебных функций (запускаются без датасета).
- `results/` — небольшие таблицы, предсказания, `atlas.csv`, `time_log.csv`.

## Быстрая проверка (без датасета и без GPU)

Из корня репозитория:

```bash
python -m unittest discover -s starter/tests -v      # инфраструктура
python -m unittest discover -s work/tests -v         # свойства учебных функций
python work/src/pipeline.py gen2d --updates 100      # 2D-стенд M7/M8
```

Только `numpy`, `pillow`, `scikit-learn` нужны для тестов; torch — для `pipeline.py`.

## Полный запуск на Pet

```bash
# 1. Данные и manifest (compact полноценен на 100 баллов)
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
python work/src/pipeline.py matrix --data-root work/data/oxford-iiit-pet   # 5 воздействий (CNN)
python work/src/pipeline.py atlas  --data-root work/data/oxford-iiit-pet   # 5 представлений × 5 воздействий
python work/src/pipeline.py m9     --data-root work/data/oxford-iiit-pet   # финал, 5 seed
python work/src/pipeline.py gen2d  --updates 1000                          # GAN/DDPM
python work/src/make_figures.py    --data-root work/data/oxford-iiit-pet   # все панели/кривые
```

Результаты уже посчитаны и лежат в `work/results/` (см. `atlas.csv`, `M*/`). Визуальные
артефакты — в `work/results/figures/`: `m1_curves`, `m2_sobel_canny`, `m3_matches`,
`m5_panels`, `m5_equivariance`, `m6_stft`, `m7_reconstruction`, `m7_prior_samples`,
`atlas_representations`, `atlas_matrix` (5×5), `robustness_matrix`, `m9_effects`. CLIP читается
из локального кэша (`local_files_only`), потому что SSL к HuggingFace на этой машине нестабилен;
веса предварительно скачиваются `huggingface_hub`.

## Фактические результаты (compact, validation)

| Представление | balanced accuracy | примечание |
|---|---|---|
| constant / pixels16 | 0.25 / 0.35 | контроль и baseline |
| HOG-lite | 0.475 | признак 1764 |
| supervised CNN | 0.400 | 40 эпох |
| contrastive CNN | 0.375 (поиск 0.335) | медиана 7 seed, коллапса нет |
| CLIP zero-shot | 0.95 val / 0.975 test | шаблон по validation |

Локализация LR-ASPP: foreground IoU 0.91, AP@0.5 0.945 (baseline 0.27). Геометрия SIFT
(validation-eval, ratio=0.6 выбран на train-стенде): inliers 0.56 → 0.997 → 1.0
(nearest → ratio → ratio+RANSAC). M9 (5 seed, eligible-набор с правилом `cropped_object`,
исключено 3.1% уровней): эффект сдвиг-аугментации −1.5 п.п., CI [−3.4, +0.3]; на полном
test −1.5 п.п., CI [−3.4, +0.3] — гипотеза **не подтверждена** (отрицательный
результат). Полная матрица 5 представлений × 5 воздействий (clean + 2 уровня × 5 семейств) —
`work/results/matrix/atlas_robustness.json` и `atlas_representations.csv`; для CLIP — фиксированная
подвыборка 5 фото на класс, остальные на полном validation.

## Демонстрационный прогон без скачивания

```bash
python work/src/pipeline.py demo
```

Строит синтетический набор в `work/data/synthetic-pet`, гоняет M0/M1/M2/M4 и 2D-стенд. Это проверка связности кода, **не** результат на Pet: числа на искусственных признаках не сравнивать с настоящими.

## Проверки и допущения

- Все учебные функции проверены на простых массивах (`work/tests/test_stages.py`), а не только сравнением с библиотекой.
- Воздействия детерминированы: seed считается из `image_id`, вида и уровня, повтор даёт те же варианты.
- `source_id == image_id`; один `source_id` — одно независимое фото; при сериях близких кадров нужен cluster bootstrap.
- Test не трогается до предрегистрации M9; режим и правила основной проверки после этого не меняются.

## Ограничения среды

На машине с Python 3.15 без колёс `opencv-python`/`scikit-image` части M3 (SIFT/RANSAC/Canny) импортируют `cv2` лениво и требуют установки OpenCV; без него запускайте M3 в отдельной среде или Colab. `numpy`, Pillow, scikit-learn и torch здесь работают.
