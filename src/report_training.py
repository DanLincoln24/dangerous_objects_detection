"""Build the image-training report from local runs or its portable JSON snapshot."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
from statistics import mean, stdev

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ('base', 'manual', 'control', 'manual_control', 'synthetic', 'combined')
LABELS = ('База', 'Ручные', 'С150', 'Ручные + С150', 'С3000', 'Ручные + С3000')
CONDITIONS = ('clean', 'noise_10', 'noise_20')
SERIES = 'training_pilot_b16_e15'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_curve(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]


def collect(output):
    sources = {}
    images = []

    def remember(path):
        sources[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()

    def copy_plot(source, name):
        if not source.is_file():
            raise FileNotFoundError(source)
        remember(source)
        target = output / 'figures' / name
        shutil.copyfile(source, target)
        images.append(target.relative_to(output).as_posix())

    records = []
    for series in (ROOT / 'data').glob('training*'):
        for path in sorted(series.glob('fold_*/*/metrics.json')):
            run = path.parent
            files = {'metrics': path, 'curve': run / 'training/results.csv',
                     'settings': run / 'settings.json', 'epochs': run / 'epochs.json'}
            for f in files.values():
                remember(f)
            records.append({'series': series.name, 'fold': int(run.parent.name[-2:]),
                            'variant': run.name, 'metrics': read_json(path),
                            'curve': read_curve(files['curve']),
                            'settings': read_json(files['settings']), 'epochs': read_json(files['epochs'])})
            if series.name == SERIES:
                for weight in ('best.pt', 'last.pt'):
                    if not (run / 'training/weights' / weight).is_file():
                        raise FileNotFoundError(run / 'training/weights' / weight)
                copy_plot(run / 'evaluation/clean/confusion_matrix_normalized.png',
                          f'fold_{run.parent.name[-2:]}_{run.name}_confusion.png')
                if run.parent.name == 'fold_01':
                    copy_plot(run / 'evaluation/clean/BoxPR_curve.png', f'fold_01_{run.name}_pr.png')
    external = []
    for path in sorted((ROOT / 'experiment_reports').glob('fold_*/**/*.csv')):
        remember(path)
        item = {'source': path.relative_to(ROOT).as_posix(), 'curve': read_curve(path)}
        metric = path.parent / 'metrics.json'
        if path.name == 'results.csv' and metric.is_file():
            remember(metric)
            item['metrics'] = read_json(metric)
            for image in sorted(path.parent.glob('*.png')):
                copy_plot(image, f'external_{image.name}')
        external.append(item)
    for path in sorted((ROOT / 'experiment_reports/training_runs_150').glob('*/training/results.csv')):
        remember(path)
        remember(path.with_name('args.yaml'))
        external.append({'source': path.relative_to(ROOT).as_posix(), 'curve': read_curve(path)})
    manifest = ROOT / 'data/training_prepared/manifest.json'
    remember(manifest)
    config = ROOT / 'data' / SERIES / 'series.json'
    remember(config)
    for code in ('notebooks/prepare_training.py', 'notebooks/training_common.py'):
        remember(ROOT / code)
    args_path = ROOT / 'data' / SERIES / 'fold_01/base/training/args.yaml'
    remember(args_path)
    provenance = {}
    asset_path = ROOT / 'data/generated/synthetic_3000/assets.jsonl'
    plan_path = asset_path.with_name('scene_plan.jsonl')
    for p in (asset_path, plan_path):
        remember(p)
    assets = [json.loads(line) for line in asset_path.read_text(encoding='utf-8').splitlines()]
    scenes = [json.loads(line) for line in plan_path.read_text(encoding='utf-8').splitlines()]
    original_ids = {p.stem[3:] for p in (ROOT / 'data/raw/base_dataset_3000/images').glob('oi_*.jpg')}
    linked = {a['id']: Path(a['source_image']).stem for a in assets
              if a['kind'] in ('firearm', 'cold_weapon') and a.get('source_image')
              and Path(a['source_image']).stem in original_ids}
    provenance['linked_targets'] = len(linked)
    provenance['linked_scenes'] = sum(s['target_id'] in linked for s in scenes)
    overlaps = []
    subset = None
    all_tests = set()
    for fold in range(1, 6):
        sets = {}
        original_splits = {}
        for split in ('train_base', 'val', 'test'):
            p = ROOT / f'data/training_prepared/fold_{fold:02}/{split}.txt'
            remember(p)
            lines = p.read_text().splitlines()
            original_splits[split] = set(lines)
            sets[split] = {Path(s).stem.removeprefix('base_oi_') for s in lines}
            expected = {'train_base': 2160, 'val': 240, 'test': 600}[split]
            if len(lines) != expected or len(set(lines)) != expected:
                raise ValueError(f'Некорректный размер или дубликаты в {p}')
        train, val, test = (original_splits[k] for k in ('train_base', 'val', 'test'))
        if train & val or train & test or val & test or all_tests & test:
            raise ValueError(f'Пересечение файлов в разбиении {fold}')
        all_tests.update(test)
        for variant in VARIANTS:
            for split in ('val', 'test'):
                p = ROOT / f'data/{SERIES}/fold_{fold:02}/{variant}/{split}.txt'
                remember(p)
                if set(p.read_text().splitlines()) != original_splits[split]:
                    raise ValueError(f'Разбиение оценки отличается в {p}')
        for variant in ('control', 'manual_control'):
            p = ROOT / f'data/{SERIES}/fold_{fold:02}/{variant}/train.txt'
            remember(p)
            ids = {Path(x).stem.removeprefix('synthetic_') for x in p.read_text().splitlines()
                   if Path(x).name.startswith('synthetic_')}
            if len(ids) != 150 or (subset is not None and ids != subset):
                raise ValueError(f'Состав 150 сцен отличается в {p}')
            subset = ids
        small = [s for s in scenes if s['id'] in subset]
        if len(small) != 150 or sum(s['class_id'] == 0 for s in small) != 75:
            raise ValueError('Не удалось подтвердить баланс 150 сцен')
        row = {'fold': fold}
        for split in ('val', 'test'):
            for prefix, pool in (('', scenes), ('small_', small)):
                row[prefix + split] = sum(linked.get(s['target_id']) in sets[split] for s in pool)
        overlaps.append(row)
    provenance['small_ids'] = sorted(subset)
    provenance['small_linked'] = sum(s['target_id'] in linked for s in small)
    if len(all_tests) != 3000:
        raise ValueError('Тестовые фолды должны покрывать 3000 уникальных фото')
    provenance['overlaps'] = overlaps
    return {'records': records, 'external': external, 'config': read_json(config),
            'training_args_yaml': args_path.read_text(encoding='utf-8'),
            'manifest': read_json(manifest), 'provenance': provenance,
            'sources_sha256': sources, 'copied_images': images}


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                     ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def build(data, out):
    main = sorted([r for r in data['records'] if r['series'] == SERIES],
                  key=lambda r: (r['fold'], VARIANTS.index(r['variant'])))
    if len(main) != 30 or {(r['fold'], r['variant']) for r in main} != {(f, v) for f in range(1, 6) for v in VARIANTS}:
        raise ValueError('Ожидалась полная серия из 30 запусков')
    if any(len(r['curve']) != 15 or r['settings']['batch'] != 16 for r in main):
        raise ValueError('Основная серия должна содержать 15 эпох с batch 16')
    for r in main:
        if r['settings']['dataset_sha256'] != data['config']['dataset_sha256']:
            raise ValueError('Разные версии данных')
        for key in ('weights_sha256', 'seed', 'optimizer', 'lr0', 'imgsz', 'torch', 'ultralytics'):
            if r['settings'][key] != data['config'][key]:
                raise ValueError(f'Настройки запусков отличаются по {key}')
    groups = {v: [r for r in main if r['variant'] == v] for v in VARIANTS}

    def values(v, condition='clean', metric='map50_95'):
        return [r['metrics']['scores'][condition][metric] for r in groups[v]]

    def summary(v, condition='clean', metric='map50_95'):
        x = values(v, condition, metric)
        return f'{mean(x):.4f} ± {stdev(x):.4f}'

    def savefig(name):
        plt.savefig(out / 'figures' / name, dpi=170, bbox_inches='tight')
        plt.close()

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    colors = plt.get_cmap('tab10').colors[:len(VARIANTS)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, condition, title in zip(axes, CONDITIONS, ('Чистый тест', 'Шум σ=10', 'Шум σ=20')):
        for i, v in enumerate(VARIANTS):
            x = values(v, condition)
            ax.errorbar(i, mean(x), yerr=stdev(x), fmt='o', color=colors[i], capsize=5)
            ax.scatter(np.linspace(i-.08, i+.08, 5), x, color=colors[i], alpha=.5, s=18)
        ax.set(title=title, xticks=range(len(VARIANTS)), xticklabels=LABELS, ylim=(.35,.75))
        ax.tick_params(axis='x', rotation=48)
        ax.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('mAP50–95, среднее ± SD и отдельные фолды')
    fig.tight_layout()
    savefig('quality.png')

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, condition, title in zip(axes, CONDITIONS, ('Чистый тест', 'Шум σ=10', 'Шум σ=20')):
        for v, label, color in zip(VARIANTS[1:], LABELS[1:], colors[1:]):
            ax.plot(range(1,6), 100*(np.array(values(v,condition))-values('base',condition)),
                    marker='o', label=label, color=color)
        ax.axhline(0, color='gray', linewidth=1)
        ax.set(title=title, xlabel='Фолд', xticks=range(1,6))
    axes[0].set_ylabel('Прирост mAP50–95 относительно базы, п.п.')
    axes[-1].legend(loc='center left', bbox_to_anchor=(1, .5))
    fig.tight_layout()
    savefig('paired_deltas.png')

    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True, sharey=True)
    for ax, v, label, color in zip(axes.flat, VARIANTS, LABELS, colors):
        curves = np.array([[x['metrics/mAP50-95(B)'] for x in r['curve']] for r in groups[v]])
        for x in curves:
            ax.plot(range(1,16), x, color=color, alpha=.25)
        ax.plot(range(1,16), curves.mean(axis=0), color=color, linewidth=2)
        ax.set(title=label, ylabel='mAP50–95 на валидации', xlabel='Эпоха')
    fig.tight_layout()
    savefig('learning.png')

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    for row, split in zip(axes, ('train', 'val')):
        for ax, loss in zip(row, ('box_loss', 'cls_loss', 'dfl_loss')):
            for v, label, color in zip(VARIANTS, LABELS, colors):
                curve = np.mean([[x[f'{split}/{loss}'] for x in r['curve']] for r in groups[v]], axis=0)
                ax.plot(range(1, 16), curve, color=color, label=label)
            ax.set(title=f'{split} / {loss}', xlabel='Эпоха', ylabel='Средняя ошибка по пяти фолдам')
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='lower center', ncol=6)
    fig.tight_layout(rect=(0, .06, 1, 1))
    savefig('losses.png')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for cls, ax, title in zip(('0','1'), axes, ('Огнестрельное оружие','Холодное оружие')):
        x = [[r['metrics']['scores']['clean']['classes'][cls]['ap50_95'] for r in groups[v]] for v in VARIANTS]
        ax.tick_params(axis='x', rotation=35)
        ax.bar(LABELS,[mean(a) for a in x],yerr=[stdev(a) for a in x],color=colors,capsize=4)
        ax.set(title=title,ylabel='AP50–95, среднее ± SD',ylim=(0,1))
    fig.tight_layout()
    savefig('classes.png')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, field, title in zip(axes, ('training_seconds','peak_reserved_gib'), ('Время обучения, мин','Пик зарезервированной VRAM, ГиБ')):
        x = [[r['metrics']['resources'][field] / (60 if field=='training_seconds' else 1) for r in groups[v]] for v in VARIANTS]
        ax.tick_params(axis='x', rotation=35)
        ax.bar(LABELS,[mean(a) for a in x],yerr=[stdev(a) for a in x],color=colors,capsize=4)
        ax.set(ylabel=title)
    fig.tight_layout()
    savefig('resources.png')

    def source_label(e):
        path = Path(e['source'])
        if 'training_runs_150' in path.parts:
            return 'Colab, ' + ('Ручные + С150' if 'manual' in path.parent.parent.name else 'С150')
        return path.parent.name + '/' + path.name

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for r in data['records']:
        if r['series']==SERIES and (r['fold']!=1 or r['variant']!='base'):
            continue
        axes[0].plot([x['epoch'] for x in r['curve']], [x['metrics/mAP50-95(B)'] for x in r['curve']],
                     marker='o', markersize=3, label=r['series'].removeprefix('training_'))
    for e in data['external']:
        if 'intermediate' in e['source']:
            continue
        axes[1].plot([x['epoch'] for x in e['curve']], [x['metrics/mAP50-95(B)'] for x in e['curve']],label=source_label(e))
    for ax,title in zip(axes,('Локальные пробы, первый фолд','Выгрузка experiment_reports')):
        ax.set(title=title,xlabel='Эпоха',ylabel='mAP50–95 на валидации')
        ax.legend(fontsize=7)
    fig.tight_layout()
    savefig('pilots.png')

    # Export all raw measurements used in the report, including each class and condition.
    rows=[]
    for r in data['records']:
        for c, score in r['metrics']['scores'].items():
            rows.append({'series':r['series'],'fold':r['fold'],'variant':r['variant'],'condition':c,
                         **{k:score[k] for k in ('map50_95','map50','precision','recall')}})
    with (out/'scores.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    clean_table=table(['Вариант','mAP50–95','mAP50','Precision','Recall'],
                      [[label]+[summary(v,metric=m) for m in ('map50_95','map50','precision','recall')]
                       for v,label in zip(VARIANTS,LABELS)])
    fold_table=table(['Фолд']+list(LABELS),[[i]+[f'{values(v)[i-1]:.3f}' for v in VARIANTS] for i in range(1,6)])
    noise_table=table(['Вариант','Чистый тест','σ=10','σ=20','Падение при σ=20, п.п.'],
                      [[label]+[summary(v,c) for c in CONDITIONS]+[f'{100*mean(a-b for a,b in zip(values(v),values(v,"noise_20"))):.2f}']
                       for v,label in zip(VARIANTS,LABELS)])
    paired=[]
    for v,label in zip(VARIANTS[1:],LABELS[1:]):
        d=[100*(a-b) for a,b in zip(values(v),values('base'))]
        half=2.776445105*stdev(d)/5**.5
        paired.append([label,f'{mean(d):+.2f}',f'{stdev(d):.2f}',f'[{mean(d)-half:+.2f}; {mean(d)+half:+.2f}]',sum(x>0 for x in d)])
    paired_table=table(['Обогащение','Средний прирост, п.п.','SD прироста','Ориентировочный 95% интервал','Фолдов с приростом'],paired)
    resource_table=table(['Вариант','Среднее время, мин','Всего, мин','Максимум занятой / зарезервированной VRAM, ГиБ','Вызовы оптимизатора, среднее'],
                         [[label,f'{mean(r["metrics"]["resources"]["training_seconds"] for r in groups[v])/60:.1f}',
                           f'{sum(r["metrics"]["resources"]["training_seconds"] for r in groups[v])/60:.1f}',
                           ' / '.join(f'{max(r["metrics"]["resources"][k] for r in groups[v]):.2f}' for k in ('peak_allocated_gib','peak_reserved_gib')),
                           f'{mean(r["metrics"]["resources"]["optimizer_steps"] for r in groups[v]):.0f}'] for v,label in zip(VARIANTS,LABELS)])
    pilots=[]
    for r in sorted(data['records'],key=lambda x:(x['settings']['epochs'],x['settings']['batch'])):
        if r['series']==SERIES and (r['fold']!=1 or r['variant']!='base'):
            continue
        ep=list(r['epochs'].values())
        pilots.append([r['series'],r['settings']['epochs'],r['settings']['batch'],
                       f'{ep[0]["seconds"]:.1f}',f'{mean(x["seconds"] for x in ep[1:]):.1f}' if len(ep)>1 else '—',
                       f'{max(x["peak_reserved_gib"] for x in ep):.2f}',
                       f'{max(x["metrics/mAP50-95(B)"] for x in r["curve"]):.3f}'])
    pilot_table=table(['Серия, только base первого фолда','Эпох','Батч','Первая эпоха, с','Следующие, среднее, с','Резерв VRAM, ГиБ','Лучший mAP50–95 на валидации'],pilots)
    ext_rows=[]
    for e in data['external']:
        best=max(e['curve'],key=lambda x:x['metrics/mAP50-95(B)'])
        ext_rows.append([source_label(e),len(e['curve']),int(best['epoch']),f'{best["metrics/mAP50-95(B)"]:.3f}',
                         f'{e["metrics"]["scores"]["clean"]["map50_95"]:.3f}' if 'metrics' in e else 'нет'])
    external_table=table(['Выгрузка','Эпох в CSV','Лучшая эпоха','mAP50–95 на валидации','mAP50–95 на чистом тесте'],ext_rows)
    best_epochs=[int(max(r['curve'],key=lambda x:x['metrics/mAP50-95(B)'])['epoch']) for r in main]
    overlap_table = table(['Фолд', 'С150, val', 'С150, test', 'С3000, val', 'С3000, test'],
                          [[x['fold'], x['small_val'], x['small_test'], x['val'], x['test']]
                           for x in data['provenance']['overlaps']])
    comparisons = []
    for left, right in [('manual', 'control'), ('manual_control', 'manual'),
                        ('synthetic', 'control'), ('combined', 'manual_control')]:
        label = ' минус '.join(LABELS[VARIANTS.index(v)] for v in (left, right))
        row = [label]
        for condition in CONDITIONS:
            diffs = [100 * (a - b) for a, b in zip(values(left, condition), values(right, condition))]
            row.append(f'{mean(diffs):+.2f} ({sum(d > 0 for d in diffs)}/5)')
        comparisons.append(row)
    contrast_table = table(['Разность, п.п.', 'Чистый тест', 'σ=10', 'σ=20'], comparisons)
    pr_links = ', '.join(f'[{label}](figures/fold_01_{v}_pr.png)' for v, label in zip(VARIANTS, LABELS))
    class_table=table(['Вариант','Огнестрельное, AP50–95','Холодное, AP50–95'],
                      [[label]+[f'{mean(x):.4f} ± {stdev(x):.4f}' for x in
                                [[r['metrics']['scores']['clean']['classes'][c]['ap50_95'] for r in groups[v]]
                                 for c in ('0','1')]] for v,label in zip(VARIANTS,LABELS)])
    plot_index=table(['Фолд']+list(LABELS),
                     [[fold]+[f'[Матрица](figures/fold_{fold:02}_{v}_confusion.png)' for v in VARIANTS]
                      for fold in range(1,6)])
    main_hours=sum(r['metrics']['resources']['training_seconds'] for r in main)/3600
    external_base=next(e for e in data['external'] if 'metrics' in e)
    intermediate=next(e for e in data['external'] if 'intermediate' in e['source'])
    if intermediate['curve'] != external_base['curve'][:len(intermediate['curve'])]:
        raise ValueError('Промежуточная выгрузка не совпадает с началом основного CSV')
    text=f'''# Эксперименты с изображениями и обучение YOLO26n

На чистом тесте наибольший средний mAP50–95 дали 150 ручных фото (0,6301). При том же числе добавленных изображений 150 синтетических сцен дали 0,6230, база без пополнения — 0,6222. При сильном шуме (σ=20) лучший средний результат у сочетания 150 ручных фото и 150 сцен (0,5275). Все оценки получены на пяти фолдах. Разброс между фолдами ограничивает выводы о преимуществе одного варианта.

## Данные и протокол

Базовый набор содержит 3 000 фото, по 1 500 на каждый класс. Ручное пополнение содержит 150 фото, синтетическое — 3 000 сцен. Класс 0 соответствует огнестрельному оружию, класс 1 — холодному. Скрипт подготовки проверил пары изображений и меток и исправил {len(data['manifest']['repaired_jpeg'])} JPEG в рабочих копиях. Список исправлений и контрольная сумма данных сохранены в [снимке исходных результатов](snapshot.json).

В каждом из пяти фолдов выделены 2 160 исходных фото для обучения, 240 для валидации и 600 для теста. Тест содержит по 300 фото каждого класса. Разбиение стратифицировано по классу и выполняется по отдельным изображениям. Каждое базовое фото входит в тест ровно одного фолда. Все шесть вариантов внутри фолда используют одинаковые val и test.

| Вариант | Исходные train | Ручные | Синтетика | Всего train | Батчей за эпоху при batch 16 |
| --- | --- | --- | --- | --- | --- |
| База | 2160 | 0 | 0 | 2160 | 135 |
| Ручные | 2160 | 150 | 0 | 2310 | 145 |
| С150 | 2160 | 0 | 150 | 2310 | 145 |
| Ручные + С150 | 2160 | 150 | 150 | 2460 | 154 |
| С3000 | 2160 | 0 | 3000 | 5160 | 323 |
| Ручные + С3000 | 2160 | 150 | 3000 | 5310 | 332 |

С150 включает по 75 сцен каждого класса из С3000. Во всех пяти фолдах оба варианта с С150 используют одни и те же сцены. В файле scores.csv им соответствуют control и manual_control. Варианты с С3000 обозначены как synthetic и combined.

Основная серия использует YOLO26n с одинаковыми начальными предобученными весами, 15 эпох, batch 16, размер входа 640, AdamW и начальный learning rate 0,001. Seed равен 47. Включены AMP и deterministic, число workers равно 2. Окружение — Ultralytics {data['config']['ultralytics']}, PyTorch {data['config']['torch']}, Python 3.13.17, NVIDIA GeForce RTX 4050 Laptop GPU с 6 ГиБ VRAM. Параметры каждого запуска включены в снимок.

Для оценки берутся веса best.pt, выбранные по валидации. После обучения они проверяются на чистом тесте и его копиях с гауссовым шумом σ=10 и σ=20 в шкале пикселей 0–255. Возмущение каждого фото воспроизводимо и одинаково для всех моделей. Геометрия и рамки сохраняются. Сводные precision и recall получены из Ultralytics, рабочий порог детекции для применения модели отдельно не выбирался.

## Пробные запуски и выбор режима

{pilot_table}

Batch 32 потребовал примерно на 1,9 ГиБ больше зарезервированной памяти, чем batch 16. Вторые эпохи обоих коротких запусков занимали около 30 секунд. Ускорение при увеличении батча в этих пробах не обнаружено. Они различаются длительностью и расписанием обучения, поэтому сравнение качества не выделяет влияние одного батча.

В 15-эпоховой пробе base валидационный mAP50–95 вырос с 0,452 на эпохе 5 до 0,599 на эпохе 10 и 0,679 на эпохе 15. Продолжение улучшения стало основанием выбрать 15 эпох. Этот прогон включён в основную серию как fold_01/base и учтён в ней один раз.

![Кривые локальных проб и отдельных выгрузок](figures/pilots.png)

## Дополнительные выгрузки experiment_reports

{external_table}

Значения всех столбцов results_intermediate_37.csv совпадают с первыми 37 эпохами 50-эпохового base. Выгрузка отражает промежуточное состояние того же прогона. Для ручного варианта в этой выгрузке сохранена только кривая за 21 эпоху, итоговых тестовых метрик нет.

50-эпоховый base имеет mAP50–95=0,639 на чистом тесте, mAP50=0,852 и время обучения 56,7 минуты. Лучшая валидация получена на эпохе 45. Выгрузка не содержит settings.json, args.yaml, списков разбиения, контрольных сумм данных и начальных весов. Батч, оборудование и полное совпадение протокола с основной серией по этим файлам подтвердить нельзя. Разницу с 15-эпоховым base первого фолда нельзя целиком приписать числу эпох. Тесты с шумом в этой выгрузке отсутствуют.

Исходные рисунки этой выгрузки сохранены в каталоге отчёта, в том числе [PR-кривая](figures/external_BoxPR_curve.png) и [матрица ошибок](figures/external_confusion_matrix_normalized.png). Их условия оценки восстанавливаются лишь частично.

[Два запуска Colab](../training_runs_150/) на первом фолде содержат только результаты валидации. В основную серию вошли 30 локальных запусков с тестовыми метриками. Результаты Colab в средние по фолдам не входят.

## Основная серия на чистом тесте

Значения в сводных таблицах представлены как среднее ± выборочное стандартное отклонение по пяти фолдам. Метрики лежат в диапазоне от 0 до 1. Разности далее выражены в процентных пунктах.

{clean_table}

{fold_table}

В таблице по фолдам указан mAP50–95 на чистом тесте.

![Средние результаты и значения отдельных фолдов](figures/quality.png)

Для оценки эффекта обогащения из результата каждого варианта вычтен результат базы на том же фолде. Интервалы в таблице рассчитаны как средняя парная разность ± 2,776 × SD / √5.

{paired_table}

Это ориентировочные t-интервалы по пяти разностям. Обучающие выборки фолдов пересекаются, независимость оценок не гарантирована. Интервалы не заменяют бутстрэп по независимым группам источников. Все интервалы прироста на чистом тесте охватывают ноль, поэтому устойчивое преимущество одного способа обогащения по этой серии не установлено.

![Парные разности с базой на каждом фолде](figures/paired_deltas.png)

## Устойчивость и классы

{noise_table}

Добавление С150 к ручным фото повысило средний mAP50–95 на 0,05 п.п. при σ=10 и на 0,57 п.п. при σ=20. При каждом уровне шума прирост наблюдался лишь на двух фолдах из пяти. В таблице ниже из результата первого варианта вычтен результат второго на том же фолде. В скобках указано число фолдов с положительной разностью.

{contrast_table}

При замене 150 синтетических сцен на 3 000 средний mAP50–95 на чистом тесте вырос в обеих парах. При σ=20 он снизился в обеих парах. Без ручных фото при σ=20 результат снизился на всех пяти фолдах, в среднем на 3,27 п.п. Вместе с объёмом данных менялось число вызовов оптимизатора.

![Качество по классам на чистом тесте](figures/classes.png)

{class_table}

Холодное оружие имеет более низкий AP50–95 во всех шести вариантах. Все метрики по классам для каждого фолда и условия сохранены в snapshot.json. Нормализованные матрицы ошибок всех 30 запусков приведены ниже. Эти рисунки относятся к оценке выбранных весов на чистом тесте.

{plot_index}

PR-кривые первого фолда для каждого варианта доступны по ссылкам {pr_links}.

## Кривые обучения и вычислительные затраты

![Валидация по эпохам, тонкие линии обозначают фолды](figures/learning.png)

У {sum(e==15 for e in best_epochs)} из 30 моделей лучшая валидационная mAP50–95 достигнута на последней эпохе. Это ограничивает вывод о сходимости при бюджете 15 эпох. Тонкие линии показывают отдельные фолды, толстая линия — среднее.

![Средние train и val ошибки по пяти фолдам](figures/losses.png)

В основной серии warmup_epochs=3, close_mosaic=10 и nbs=64. Mosaic отключается начиная с шестой эпохи 15-эпохового запуска. Смена режима аугментации влияет на форму кривых. Номинальный batch 16 сочетается с накоплением градиентов, поэтому один батч не равен одному обновлению весов. Число вызовов оптимизатора измерено отдельно, при AMP часть вызовов может пропустить обновление.

{resource_table}

Суммарное время эпох основной серии составило {format(main_hours, '.2f').replace('.', ',')} часа. Оно включает валидацию внутри обучения и исключает отдельные финальные оценки, подготовку данных и паузы между ручными запусками. Поле last_invocation_wall_seconds в снимке отражает последний вызов обучения. Пики VRAM измерены для обучения, отдельные тестовые оценки в этот замер не входят.

![Ресурсы основной серии, среднее и SD](figures/resources.png)

При сравнении ручного пополнения с С150 объём обучения совпадает. В обоих случаях модель обрабатывает 145 батчей за эпоху. На чистом тесте средняя разница составила 0,71 п.п. в пользу ручных фото. С3000 требует 323 батча за эпоху, поэтому одинаковое число эпох здесь уже не означает одинаковые вычислительные затраты.

## Ограничения выборки

По ID исходных Open Images в базе найдены источники {data['provenance']['linked_targets']} целевых вырезок. Они встречаются в {data['provenance']['small_linked']} из 150 сцен С150 и в {data['provenance']['linked_scenes']} из 3 000 сцен С3000. По принятому допущению такие сцены оставлены в обучении. Таблица показывает, у скольких сцен исходное фото вырезки попало в валидацию или тест того же фолда.

{overlap_table}

Подсчёт выполнен по source_image из assets.jsonl и target_id из scene_plan.jsonl. Это проверка совпадающих ID целевых источников. Близкие дубликаты, серии съёмки и прочие связи между изображениями этим подсчётом не проверялись. Пересечение источников с val способно влиять на выбор best.pt, пересечение с test — на оценку обобщения.

Основная оценка относится к двум классам и базовому распределению Open Images и Granada. Отдельная проверка сцен реального досмотра и изображений без опасных объектов не проводилась. Гауссов шум покрывает один тип искажений. Один seed обучения не позволяет отделить влияние случайности обучения от влияния разбиений. Пробные оценки первого фолда уже просматривались при выборе бюджета, этот фолд нельзя считать полностью нетронутым тестом подбора протокола.

## Воспроизведение и источники

Отчёт собран скриптом src/report_training.py. В [snapshot.json](snapshot.json) сохранены метрики, кривые, параметры и SHA-256 исходных файлов. [scores.csv](scores.csv) содержит общие тестовые метрики всех локальных запусков. После клонирования эти файлы и рисунки позволяют прочитать отчёт без data/. Для повторного обучения потребуются внешние изображения и YOLO-метки, описанные в README, а для обновления отчёта из исходных запусков — сохранённые результаты и experiment_reports.

```powershell
.\\.venv\\Scripts\\python.exe src/report_training.py
```

Повторная сборка таблиц и производных графиков из сохранённого снимка выполняется отдельно. Исходные скопированные рисунки уже входят в каталог отчёта.

```powershell
.\\.venv\\Scripts\\python.exe src/report_training.py --snapshot experiment_reports/training_experiments/snapshot.json
```

Код протокола находится в notebooks/prepare_training.py и notebooks/training_common.py. Редактуру текста выполнил Codex с использованием локальных проверок навыка Zero Slop. Фактические выводы относятся к описанной выборке и режиму обучения.
'''
    (out/'report.md').write_text(text,encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot',type=Path)
    args=parser.parse_args()
    output=ROOT/'experiment_reports/training_experiments'
    (output/'figures').mkdir(parents=True,exist_ok=True)
    data=read_json(args.snapshot) if args.snapshot else collect(output)
    build(data,output)
    (output/'snapshot.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(output/'report.md')


if __name__=='__main__':
    main()
