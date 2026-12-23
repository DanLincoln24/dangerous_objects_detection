# Dangerous Objects Detection — датасеты и модели

Проект посвящён сравнению ручного и синтетического обогащения данных для обнаружения опасных предметов при досмотре вещей. Формат разметки — YOLO Detection:

- `0 firearm` — огнестрельное оружие;
- `1 cold_weapon` — холодное оружие.

## Данные для локального обучения

В клоне репозитория отсутствуют изображения и YOLO-разметка трёх датасетов. Откройте [первую](https://drive.google.com/drive/folders/17H2CQY9PGUOHVrYbZo5pRFg03Sg6GnJ6?usp=sharing), [вторую](https://drive.google.com/drive/folders/1Az394byglVXgxwWaOjbr01FeyxqLhqW2?usp=sharing) и [третью](https://drive.google.com/drive/folders/1yDtdacsNXA3xW9bL3ozC1-hb50tTh5Kg?usp=sharing) папки Google Drive. Сопоставьте каждую папку по названию в интерфейсе Drive.

Из каждой папки скачайте только **`images/` и `labels/`**. Если скачивание даёт ZIP, распакуйте его и поместите эти две вложенные папки непосредственно по следующим путям:

| Папка на Drive | Путь внутри клона | Ожидаемые файлы |
|---|---|---|
| `base_dataset_3000` | `data/raw/base_dataset_3000/` | 3 000 JPG и 3 000 TXT |
| `manual_150` | `data/raw/manual_150/` | 149 JPG, 1 PNG и 150 TXT |
| `synthetic_3000` | `data/generated/synthetic_3000/` | 3 000 JPG и 3 000 TXT |

У ручного набора сохраните вложенные каталоги внутри `images/`. Выбирайте обычную папку `labels/`. Для обучения можно пропустить маски, вторую разметку, старые YAML, исходные ассеты, метаданные, отчёты и `synthetic_3000_aug25/`. Скрипт подготовки проверит все 6 150 пар и создаст YAML для фолдов. Папка `data/` находится внутри локального клона и исключена из Git.

## Запуск локального обучения

Установите [PyTorch с поддержкой CUDA](https://pytorch.org/get-started/locally/) для своей видеокарты. Из корня репозитория в PowerShell выполните:

```powershell
python -c "import torch; assert torch.cuda.is_available(), 'CUDA недоступна'"
python -m pip install -r notebooks/requirements-training.txt
python notebooks/prepare_training.py
if ($LASTEXITCODE -ne 0) { throw "Подготовка данных завершилась ошибкой" }
foreach ($fold in 1..5) {
    python ("notebooks/train_fold_{0:D2}.py" -f $fold)
    if ($LASTEXITCODE -ne 0) { throw "Обучение фолда $fold завершилось ошибкой" }
}
python notebooks/summarize_training.py
```

Для основной серии используются Python-скрипты из `notebooks/`. Каждый фолд запускает четыре варианта обучения YOLO26n. Итоги сохраняются в `data/training_runs/summary/`. Настройки GPU, короткий пробный запуск и продолжение после прерывания описаны в [инструкции по обучению](notebooks/TRAINING.md).

## Результаты экспериментов с изображениями

[Рабочий отчёт по обучению](experiment_reports/training_experiments/report.md) содержит пробные запуски, пять фолдов шести вариантов и отдельные выгрузки. Графики, таблица тестовых метрик и снимок исходных измерений сохранены в `experiment_reports/training_experiments/` и доступны без `data/`.

Графики, метрики по эпохам и параметры двух дополнительных прогонов с 150 синтетическими сценами лежат в [experiment_reports/training_runs_150/](experiment_reports/training_runs_150/). Скрипт для Colab находится в [notebooks/train_colab_150.py](notebooks/train_colab_150.py).

Для локальной серии с подготовленными данными из `data/training_prepared` используйте команды ниже. Вариант `control` добавляет к базе 150 синтетических сцен (по 75 на класс, seed 47), `manual_control` добавляет ещё 150 ручных фото. Списки для второго варианта создаются автоматически. В Colab сохранена валидация первого фолда. Для сопоставимых тестовых метрик нужны все пять локальных фолдов или отдельная оценка весов Colab на трёх тестовых наборах.

```powershell
foreach ($fold in 1..5) {
    python ("notebooks/train_fold_{0:D2}.py" -f $fold) --extra-150 --epochs 15 --batch 16 --runs data/training_pilot_b16_e15
    if ($LASTEXITCODE -ne 0) { throw "Ошибка на фолде $fold" }
}
python notebooks/summarize_training.py --runs data/training_pilot_b16_e15 --all-variants
```

Сводка шести вариантов сохраняется в `data/training_pilot_b16_e15/summary/`. Для полного сравнения нужны также 20 основных запусков в том же каталоге серии. Рабочий отчёт `src/report_training.py` включает все 30 локальных запусков и отдельно показывает валидацию двух запусков Colab.

Отчёт пересобирается из локальных результатов командой `python src/report_training.py`. Нужны зависимости `notebooks/requirements-training.txt`, каталоги `data/training_smoke`, `data/training_pilot_b16`, `data/training_pilot_b32_e3`, `data/training_pilot_b16_e15`, сохранённые выгрузки в `experiment_reports/fold_01_2026-12-15/`, выгрузки Colab в `experiment_reports/training_runs_150/`, манифест и списки фолдов из `data/training_prepared`, а также `assets.jsonl`, `scene_plan.jsonl` синтетики и имена изображений базового набора. Для повторной сборки таблиц и производных графиков из сохранённого снимка используйте `python src/report_training.py --snapshot experiment_reports/training_experiments/snapshot.json`. Код проверяет полную основную серию и совпадение сохранённых настроек, контрольных сумм данных и начальных весов.

## Полная структура данных

Для генерации сцен, аугментации и аудита используется расширенная структура:

```text
data/
├── raw/
│   ├── base_dataset_3000/       # исходный набор и YOLO-разметка
│   └── manual_150/              # ручное обогащение и реестр источников
├── source_assets/               # исходные изображения, маски и реестры
├── compositing_assets/          # подготовленные фоны и вырезки
└── generated/
    ├── synthetic_3000/          # синтетическое обогащение
    └── synthetic_3000_aug25/    # версия с аугментацией 750 сцен
```

Базовый набор содержит 3 000 изображений: по 1 500 для каждого класса. Источники — Google Open Images V7 и University of Granada (OD-WeaponDetection). Синтетический набор содержит 3 000 сцен размером 1280 × 1024, также сбалансированных по классам.

В синтетических наборах вместе с `images/` сохраняются `labels/`, `target_masks/`, `metadata/`, `data.yaml`, расписание сцен и отчёты. В аугментированной версии `selection.json` содержит список выбранных сцен. Эти файлы следует хранить вместе с изображениями. После переноса абсолютный путь в `data.yaml` необходимо обновить.

При разделении данных на обучение и оценку учитывайте происхождение изображений: часть исходных фотографий целевых объектов синтетического набора встречается в базовом наборе. Связанные источники нужно распределять согласованно, чтобы избежать утечки.

## Генерация и аугментация

Генератор формирует каталог ассетов, расписание и сцены с YOLO-разметкой. Из корня проекта в PowerShell:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-compositing.txt
.\run_compositing.ps1
```

Параметры, отдельные этапы и продолжение запуска описаны в [COMPOSITING.md](COMPOSITING.md).

Аугментация создаёт отдельную версию набора: случайно выбирает 750 сцен с `seed=47` и умеренно меняет яркость, контраст и качество изображения без изменения геометрии. Установка и запуск описаны в [AUGMENTATION.md](AUGMENTATION.md).

## Код и анализ

- `src/source_assets/` — инструменты получения и учёта исходных ассетов.
- `src/compositing*.py` и `src/prepare_compositing_assets.py` — подготовка и генерация сцен.
- `src/augment_synthetic.py` — аугментация выбранных сцен.
- `notebooks/table_eda.ipynb` — разведочный анализ базового набора.
- `reports/codebook.md` — описание классов и разметки; `reports/synthetic_codebook.md` — рабочие заметки по синтетическим данным.
