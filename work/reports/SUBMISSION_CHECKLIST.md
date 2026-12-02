# Проверка финальной сдачи

- [x] Указаны авторы (Зверев Д. С., Александров Д. Д.), индивидуальный вклад (`work/reports/CONTRIBUTION.md`) и выбранный режим данных (`compact`).
- [x] Есть README с быстрым восстановлением таблиц и полным запуском обучения (`work/README.md`).
- [x] Приложены исходный код и собственные тесты M1–M8 (`work/src/`, `work/tests/` — 84 теста, `starter/tests/` — 24 теста; в окружении проекта проходят).
- [x] Есть обязательный интерфейс `classify(image)`, `retrieve(image, k=5)`, `localize(image)` (`work/src/interface.py`), демонстрационный ноутбук `work/notebooks/interface_demo.ipynb` и сохранённый пример ответа `work/results/interface_smoke.json`.
- [x] Manifest, его хеш (`57295f28…`, полное значение в `work/manifests/manifest.json`), исключения и происхождение данных зафиксированы.
- [x] Нет пересечений исходных объектов между частями (source_id проверяется) и настройки по test (CLIP-шаблон и C проб выбраны по validation; статус открытия test для M9 описан ниже).
- [x] Есть восемь карточек экспериментов (M0–M8) и две карточки статей.
- [x] Предрегистрация M9 сохранена в исходном виде (`work/reports/M9_PREREGISTRATION.md`); фактический анализ M9 выполнен как post-test corrective/exploratory и описан отдельно — исходная предрегистрация не переписывается.
- [x] Два условия M9 выполнены для трёх парных seeds (17/29/43) с одинаковым бюджетом — 6 запусков по 40 эпох (`work/results/M9/final_report.json`).
- [x] Пообъектные предсказания позволяют восстановить таблицы и парные интервалы (`work/results/*/predictions.csv`).
- [x] Итоговые графики собраны (`work/results/figures/`): m1_curves, m2_sobel_canny, m3_matches, m4_clip_heatmap, m5_panels, m5_equivariance, m6_stft, m7_reconstruction, m7_prior_samples, atlas_representations, atlas_matrix (matched n=20), robustness_matrix, m9_effects. Split, размер набора и единица анализа указаны в соответствующих карточках и в `atlas.csv` (сами подписи графиков короткие).
- [x] Отчёт честно описывает полученные результаты, включая отрицательный exploratory-результат M9, конкретные ошибки моделей с `image_id`, ограничения и следующий опыт.
- [ ] Независимый проверяющий смог выполнить запуск — назначить рецензента (`work/reports/REVIEW.md`); Часть B не заполнена, запуск чужого проекта не подтверждён.
- [x] Checkpoint сохранён в `work/checkpoints/M1_cnn.pt` (encoder/head/optimizer + конфигурация, 6164 параметра); директория в `.gitignore`, передаётся отдельным архивом; веса восстанавливаются и из кода, и seeds.
- [x] Не включены секреты, скачанные среды и ненужные кэши (данные и checkpoints в `.gitignore`).
- [x] Журнал существенной внешней помощи заполнен (`work/reports/AI_LOG.md`).
- [x] Для работы в паре: есть журнал вклада с ротацией ролей `реализует/проверяет` (`work/reports/CONTRIBUTION.md`). Индивидуальная защита каждым участником пока не подтверждена — пункт остаётся открытым.

Дата, версия/коммит, проверяющий: __________

## Сводка фактических результатов (compact, validation)

| Этап | Метрика | Значение |
|---|---|---|
| M0 baseline | balanced acc | 0.350 (константа 0.25); near-duplicate кандидатов 0 |
| M1 CNN | balanced acc (10 эпох) | 0.225 без аугментации / 0.225 со сдвигом; overfit-8 = 1.0 |
| M2 HOG-lite | balanced acc | 0.475 (pixels 0.35) |
| M3 SIFT | inliers nearest→ratio→ransac (validation-eval, ratio=0.6 на train) | 0.56 → 0.997 → 1.0 |
| M4 contrastive | probe / precision@5 (медиана 7 seed, разброс большой) | 0.375 / 0.290 |
| M4 CLIP | val / test; retrieval val / test | 0.95 / 0.975; 0.86 / 0.8475 |
| M5 LR-ASPP | foreground IoU / AP@0.5 (val; test) | 0.910 / 0.945 (baseline 0.27); test IoU 0.925 |
| M5 NMS / эквивариантность | kept 2/5 / согласие | 0.983 |
| M7 VAE / PCA | recon NLL (β=0 15 эпох / β=1 / PCA-8) | 6.015 / 6.332 / 2.065 |
| M7/M8 2D | покрыто мод GAN (500 upd) / DDPM (1000 upd) | 2/8 (вне мод 0.932) / 8/8 (вне мод 0.646) |
| M9 shift-aug (exploratory) | эффект B−A: искаж. (eligible 75) / clean, 95% CI (3 seed) | −3.57 п.п. [−6.88,−0.65] / −4.05 п.п. [−7.73,−0.05]; полный test (sensitivity): −2.92 п.п. [−6.04,+0.21] |
