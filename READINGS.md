# Материалы для чтения и исследования

Основной маршрут — до часа чтения в неделю. Читайте указанный фрагмент, выписывайте одно проверяемое утверждение и отвечайте на вопрос. Полное воспроизведение результатов больших статей не требуется. Указанные ниже эксперименты курса — адаптации к учебному бюджету, а не обещание повторить опубликованную точность.

## Обязательные фрагменты

| Код и этап | Источник и фрагмент | Вопрос к тексту | Результат чтения |
|---|---|---|---|
| R0, M0 | [PyTorch — Datasets and DataLoaders](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html): собственный Dataset, итерация; [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/): описание разметки | Где заканчивается хранение объекта и начинается случайная аугментация? | Контракт одного элемента Dataset; схема разделения данных |
| R1, M1 | He et al., [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385), 2016: §3.1–3.2 и рисунок residual block; [CrossEntropyLoss](https://docs.pytorch.org/docs/2.14/generated/torch.nn.CrossEntropyLoss.html): Input/Target | Почему residual mapping отличается от простого увеличения числа слоёв? Что должно поступать на вход лосса? | Граф блока, производная и пример форм тензоров |
| R2, M2 | Dalal & Triggs, [Histograms of Oriented Gradients for Human Detection](https://lear.inrialpes.fr/people/triggs/pubs/Dalal-cvpr05.pdf), 2005: вычисление градиентов, orientation binning и block normalization; резервный вход — [страница публикаций автора](https://lear.inrialpes.fr/people/triggs/pubs.html) | Какое преобразование компенсирует нормировка, а какое она компенсировать не может? | Описание HOG-lite и два отличия от полной схемы авторов |
| R3, M3 | Lowe, [Distinctive Image Features from Scale-Invariant Keypoints](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf), 2004: обзор четырёх стадий; разделы Orientation assignment, Local image descriptor, Keypoint matching | Откуда берутся устойчивости к масштабу и повороту? Почему отношение двух расстояний информативнее одного? | Иллюстрация одной стадии и контрпример для matching |
| R4, M4 | Chen et al., [A Simple Framework for Contrastive Learning of Visual Representations](https://proceedings.mlr.press/v119/chen20j.html), 2020: §2, Algorithm 1, схема augmentations; выбрать одну абляцию | Чем отличаются encoder и projection head? Как позитивные пары задают желаемую нечувствительность? | Схема 2N эмбеддингов и одна осмысленная абляция |
| R5, M4 | Radford et al., [Learning Transferable Visual Models From Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a.html), 2021: Figure 1, обучение и zero-shot classifier | В каком смысле zero-shot обходится без целевых train-меток и какая информация всё равно поступает в текстовом запросе? | Три prompt-шаблона до измерения и объяснение источников преимущества CLIP |
| R6, M5 | Ronneberger et al., [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597), 2015: архитектура, skip-связи, функция потерь; [карточка LR-ASPP torchvision](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.segmentation.lraspp_mobilenet_v3_large.html) | Чем пространственные skip-связи полезны сегментации? Почему модель, которой вы пользуетесь, не следует называть U-Net? | Схема encoder–decoder и корректное название фактически запущенной модели |
| R7, M6 | Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762), 2017: §3.2 и §3.5; Dosovitskiy et al., [An Image Is Worth 16×16 Words](https://arxiv.org/abs/2010.11929), ICLR 2021: §3.1 и Figure 1 | Что attention знает о позиции до добавления позиционных признаков? Какие оси перемножаются? | Таблица форм и тест двух разных перестановок |
| R8, M6 | Hinton et al., [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531), 2015: soft targets и температура | Какие отношения между классами отсутствуют в argmax-метке? | Расчёт на четырёх логитах и объяснение множителя T² |
| R9, M5 | Carion et al., [End-to-End Object Detection with Transformers](https://arxiv.org/abs/2005.12872), 2020: Figure 2, bipartite matching loss | Почему object queries не равны заранее назначенным классам? Что препятствует многократному сопоставлению одному объекту? | Короткое сравнение matching, NMS и порогового отсечения |
| R10, M7 | Kingma & Welling, [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114), ICLR 2014: §2, Gaussian encoder/decoder, аналитическая KL в приложении | Что оптимизируется вместо недоступного log-likelihood? Через какой путь проходит градиент? | Вывод KL и схема reparameterization |
| R11, M7 | Goodfellow et al., [Generative Adversarial Networks](https://arxiv.org/abs/1406.2661), 2014: постановка игры и Algorithm 1 | На каком шаге и почему нужен detach? Почему значение одного лосса не удостоверяет качество генератора? | Проверка обновления параметров и диагностика mode collapse |
| R12, M8 | Ho et al., [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239), 2020: §2–3, формула прямого процесса и Algorithms 1–2 | Как тренироваться на одном случайном t, а генерировать последовательностью переходов? | Соответствие формул индексам кода и проверка моментов |
| R13, M9 | Ericsson, Gouk & Hospedales, [Why Do Self-Supervised Models Transfer? Investigating the Impact of Invariance on Downstream Tasks](https://arxiv.org/abs/2111.11398), BMVC 2022: введение, измерение инвариантности, выбранный эксперимент | Какая инвариантность полезна именно вашей задаче? Что в вашем протоколе совпадает с работой, а что изменено? | Таблица «утверждение авторов — наша проверка — граница вывода» |

На неделе 7 читается R9, на неделе 8 — R6; на неделе 9 у R7 обязателен только вывод attention и схема ViT, у R8 — один числовой пример. На неделе 10 у R10 главное — формула и путь градиента, у R11 — алгоритм обновлений. Не пытайтесь глубоко прочитать четыре полные статьи за один вечер.

## Опоры для кратких разборов лекционных тем

Эти фрагменты используются для таблиц и расчётов в M1–M7 в пределах времени на чтение. Просмотрите указанную схему или абзац; целые статьи и дополнительные карточки по этому списку не требуются. Основой остаётся соответствующий фрагмент лекции из COURSE_MAP.

| Этап | Фрагмент | Что уточнить |
|---|---|---|
| M1 | Howard et al., [MobileNets](https://arxiv.org/abs/1704.04861), §3.1 и Figure 2; документация [BatchNorm2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm2d.html), [InstanceNorm2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.InstanceNorm2d.html), [LayerNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html): форма и оси статистик | Depthwise и pointwise, число параметров; отличие от пространственной факторизации; оси нормировки |
| M2 | [OpenCV: Canny Edge Detection](https://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html): последовательность стадий и аргументы `Canny` | Подавление немаксимумов и hysteresis; Gaussian blur в нашем опыте выполняется явно до вызова Canny |
| M4 | He et al., [Momentum Contrast](https://arxiv.org/abs/1911.05722), Figure 1, §3.2; раздел Pretext tasks в §2 | Очередь и momentum-энкодер; contrastive loss и pretext-задача описывают разные стороны постановки |
| M5, неделя 7 | [Fast R-CNN](https://arxiv.org/abs/1504.08083), Figure 1; [Faster R-CNN](https://arxiv.org/abs/1506.01497), схема RPN; [YOLO](https://arxiv.org/abs/1506.02640), Figure 2; [YOLO9000](https://arxiv.org/abs/1612.08242), абзац Convolutional With Anchor Boxes | Где общая карта признаков, где получаются регионы, что означает одностадийная детекция; различие YOLO v1/v2 |
| M5, неделя 8 | [FCN](https://arxiv.org/abs/1411.4038), схема skip-архитектуры; U-Net из R6; [Mask R-CNN](https://arxiv.org/abs/1703.06870), Figure 1 | Пиксельная карта класса, отдельная маска экземпляра, ветвь предсказания ключевых точек |
| M6 | Liu et al., [Swin Transformer](https://arxiv.org/abs/2103.14030), Figures 2–3; R7: multi-head и CLS; Hinton et al. из R8, §2.1 | Сдвинутые окна и иерархия; формы тензоров; условия приближения дистилляции к MSE центрированных логитов |
| M7 | [scikit-learn PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html): `fit`, `transform`, `inverse_transform`; R10: ELBO и Gaussian encoder/decoder | Train-only центрирование и линейная реконструкция; различие reconstruction, prior и приближённого posterior |

Выборочные исторические сведения, биологические аналогии, названия моделей из ответов на вопросы и перспективные направления имеют уровень «контекст» в COURSE_MAP. Отдельного реферата по ним нет.

## Две углублённые карточки

Выберите по одному источнику из двух групп. Время — примерно два часа на карточку, распределённые между несколькими неделями. Одна страница текста плюс один собственный рисунок или расчёт достаточны.

| Группа | Варианты | Что расширяет |
|---|---|---|
| Представления и геометрия | Полная R3, R4, R5 или R13; Zhang, [Making Convolutional Networks Shift-Invariant Again](https://proceedings.mlr.press/v97/zhang19a.html), 2019; Wang & Isola, [Understanding Contrastive Representation Learning through Alignment and Uniformity on the Hypersphere](https://proceedings.mlr.press/v119/wang20k.html), 2020 | Сопоставление, aliasing, выбор позитивных пар, предотвращение коллапса, перенос |
| Генерация и эксперимент | Полная R10 или R12; Nichol & Dhariwal, [Improved Denoising Diffusion Probabilistic Models](https://proceedings.mlr.press/v139/nichol21a.html), 2021; Bouthillier et al., [Accounting for Variance in Machine Learning Benchmarks](https://arxiv.org/abs/2103.03098), 2021 | Расписания, стоимость генерации, случайность обучения и корректность сравнения |

Карточка отвечает на шесть вопросов: какая проблема; какая идея; какие допущения; какой опыт решающий; какую уменьшенную проверку делаем мы; какой результат нельзя переносить с нашего стенда на исходную работу. Для статьи с недоступным PDF выберите другой источник из той же группы; платная подписка не требуется.

## Практическая документация

- [Torchvision OxfordIIITPet](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.OxfordIIITPet.html) — загрузка изображений, категорий и segmentation targets.
- [Transformers CLIP](https://huggingface.co/docs/transformers/model_doc/clip) — модель и штатная обработка изображения/текста.
- [OpenCV SIFT](https://docs.opencv.org/4.x/da/df5/tutorial_py_sift_intro.html) — ключевые точки и дескрипторы; это справка к реализации, не замена R3.
- [scikit-image HOG](https://scikit-image.org/docs/stable/auto_examples/features_detection/plot_hog.html) — последовательность операций и библиотечная визуализация; используйте как дополнительный разбор R2.
- [Google Colab FAQ](https://research.google.com/colaboratory/faq.html) — сохранение файлов, временная среда и ограничения ресурсов.

Ссылки на научные публикации ведут на статьи или страницы авторов/издателей. Для кода фиксируйте фактически установленные версии: адрес документации `stable` со временем меняется.
