"""Create a deterministic, photometrically augmented copy of 25% of scenes."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')
import albumentations as A
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/generated/synthetic_3000'
DEFAULT_OUTPUT = ROOT / 'data/generated/synthetic_3000_aug25'
SIZE = (1280, 1024)
SEED = 47
SELECT_COUNT = 750


def load_plan():
    with (SOURCE / 'scene_plan.jsonl').open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def selected_scenes(plan):
    if len(plan) != 3000:
        raise ValueError('Expected 3,000 entries in the source scene plan')
    # Sampling the plan does not inspect images outside the chosen subset.
    return random.Random(SEED).sample(plan, SELECT_COUNT)


def item_seed(sid):
    return int.from_bytes(hashlib.sha256(f'{SEED}:{sid}'.encode()).digest()[:4], 'big')


def write_json(path, value):
    temp = path.with_suffix(path.suffix + '.part')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    temp.replace(path)


def create_dirs(output):
    output.mkdir(parents=True, exist_ok=False)
    for folder in ('images', 'labels', 'target_masks', 'metadata'):
        (output / folder).mkdir()


def compare_label(mask, label, expected_class):
    if mask.size != SIZE:
        raise ValueError(f'Unexpected target mask dimensions: {mask.size}')
    bbox = mask.getbbox()
    if not bbox:
        raise ValueError('Empty target mask')
    parts = label.split()
    if len(parts) != 5 or int(parts[0]) != expected_class:
        raise ValueError('Invalid YOLO label or class')
    x0,y0,x1,y1 = bbox
    expected = ((x0+x1)/(2*SIZE[0]), (y0+y1)/(2*SIZE[1]), (x1-x0)/SIZE[0], (y1-y0)/SIZE[1])
    if any(abs(float(value)-reference) > 1e-8 for value, reference in zip(parts[1:], expected)):
        raise ValueError('YOLO bounding box does not match target mask')


def augment_one(scene, destination):
    cv2.setNumThreads(0)
    sid = scene['id']
    output = Path(destination)
    try:
        seed = item_seed(sid)
        rng = random.Random(seed)
        brightness = rng.choice((-1, 1)) * rng.uniform(.05, .12)
        contrast = rng.uniform(-.10, .10)
        effects = [A.RandomBrightnessContrast(brightness_limit=(brightness, brightness),
                                               contrast_limit=(contrast, contrast), p=1)]
        params = {'brightness_shift_fraction': brightness, 'contrast_shift_fraction': contrast}
        choice = rng.random()
        if choice < .20:
            sigma = rng.uniform(.35, .65)
            effects.append(A.GaussianBlur(blur_limit=(3, 3), sigma_limit=(sigma, sigma), p=1))
            params.update({'extra_effect': 'gaussian_blur', 'kernel': 3, 'sigma': sigma})
        elif choice < .40:
            std = rng.uniform(.005, .012)
            effects.append(A.GaussNoise(std_range=(std, std), mean_range=(0, 0), p=1))
            params.update({'extra_effect': 'gaussian_noise', 'std_fraction': std})
        else:
            params['extra_effect'] = 'none'
        with Image.open(SOURCE / 'images' / (sid + '.jpg')) as source_image:
            source_image.load()
            if source_image.size != SIZE:
                raise ValueError(f'Unexpected source image dimensions: {source_image.size}')
            original = np.asarray(source_image.convert('RGB'))
        transformed = A.Compose(effects, seed=seed)(image=original)['image']
        if np.array_equal(original, transformed):
            raise ValueError('Augmentation produced no pixel change')
        image_path = output / 'images' / (sid + '.jpg')
        image_temp = image_path.with_suffix('.jpg.part')
        Image.fromarray(transformed).save(image_temp, format='JPEG', quality=95, subsampling=0)
        with Image.open(image_temp) as check:
            check.load()
            if check.size != SIZE or np.array_equal(original, np.asarray(check.convert('RGB'))):
                raise ValueError('Saved augmented JPEG has wrong size or unchanged pixels')
        image_temp.replace(image_path)
        for folder, ext in (('labels', '.txt'), ('target_masks', '.png')):
            shutil.copyfile(SOURCE / folder / (sid + ext), output / folder / (sid + ext))
        with Image.open(output / 'target_masks' / (sid + '.png')) as mask:
            mask.load()
            compare_label(mask, (output / 'labels' / (sid + '.txt')).read_text(encoding='utf-8'), scene['class_id'])
        metadata = json.loads((SOURCE / 'metadata' / (sid + '.json')).read_text(encoding='utf-8'))
        metadata['augmentation'] = {'source_scene_id': sid, 'selection_seed': SEED, 'scene_seed': seed,
                                    'library': 'albumentations', 'library_version': A.__version__,
                                    'geometry_changed': False, 'parameters': params,
                                    'jpeg_quality': 95, 'jpeg_subsampling': 0}
        write_json(output / 'metadata' / (sid + '.json'), metadata)
        return {'scene_id': sid, 'class_id': scene['class_id'], 'scene_seed': seed, 'parameters': params}
    except Exception as exc:
        return {'scene_id': sid, 'error': f'{type(exc).__name__}: {exc}'}


def process(scenes, output, workers):
    start = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = (pool.submit(augment_one, scene, str(output)) for scene in scenes)
        # Submit all jobs before waiting; results are reported in plan order.
        jobs = list(jobs)
        for job in jobs:
            results.append(job.result())
            if len(results) % 100 == 0:
                print(f'Augmented and checked {len(results)}/{len(scenes)}', flush=True)
    elapsed = time.perf_counter() - start
    return results, elapsed


def comparison_sheet(scenes, output):
    examples = scenes[:8]
    thumb = (320, 256)
    row_height = 280
    sheet = Image.new('RGB', (640, row_height * len(examples)), 'white')
    draw = ImageDraw.Draw(sheet)
    for i, scene in enumerate(examples):
        sid = scene['id']
        for j, path in enumerate((SOURCE / 'images' / (sid + '.jpg'), output / 'images' / (sid + '.jpg'))):
            with Image.open(path) as im:
                sample = ImageOps.contain(im.convert('RGB'), thumb, Image.Resampling.LANCZOS)
            sheet.paste(sample, (j * thumb[0], i * row_height + 24))
            draw.text((j * thumb[0] + 5, i * row_height + 5), f'{sid}  {"original" if not j else "augmented"}', fill='black')
    sheet.save(output / 'comparison.jpg', quality=90)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('pilot', 'full'), required=True)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be at least one')
    output = (args.output or (ROOT / 'data/generated/synthetic_aug25_pilot_20'
                              if args.stage == 'pilot' else DEFAULT_OUTPUT)).resolve()
    if output == SOURCE.resolve() or SOURCE.resolve() in output.parents:
        raise ValueError('Output must be separate from the source dataset')
    plan = load_plan()
    selected = selected_scenes(plan)
    scenes = selected[:20] if args.stage == 'pilot' else selected
    create_dirs(output)
    write_json(output / 'selection.json', {'seed': SEED, 'sample_size': SELECT_COUNT,
                                           'selected_scene_ids': [x['id'] for x in selected]})
    results, elapsed = process(scenes, output, args.workers)
    errors = [x for x in results if 'error' in x]
    report = {'stage': args.stage, 'selection_seed': SEED,
               'processed': len(results)-len(errors), 'errors': errors, 'seconds': round(elapsed, 2),
               'workers': args.workers, 'class_counts': dict(Counter(str(x['class_id']) for x in results if 'class_id' in x)),
               'effects': dict(Counter(x['parameters']['extra_effect'] for x in results if 'parameters' in x)),
               'results': results, 'unselected_checked': False}
    write_json(output / 'augmentation_report.json', report)
    if errors:
        raise RuntimeError(f'{len(errors)} selected scenes failed; see augmentation_report.json')
    if args.stage == 'pilot':
        comparison_sheet(scenes, output)
        print(f'Pilot: {len(scenes)} checked in {elapsed:.1f} seconds; preview: {output / "comparison.jpg"}', flush=True)
        return
    selected_ids = {x['id'] for x in selected}
    # Deliberately only copy the other 2,250 complete sets; do not open, hash or validate them.
    copied = 0
    try:
        for scene in plan:
            sid = scene['id']
            if sid in selected_ids:
                continue
            for folder, ext in (('images','.jpg'),('labels','.txt'),('target_masks','.png'),('metadata','.json')):
                shutil.copyfile(SOURCE / folder / (sid + ext), output / folder / (sid + ext))
            copied += 1
    except Exception as exc:
        report['errors'].append({'phase': 'copy', 'scene_id': sid, 'error': f'{type(exc).__name__}: {exc}'})
        report['unselected_copied'] = copied
        write_json(output / 'augmentation_report.json', report)
        raise
    shutil.copyfile(SOURCE / 'scene_plan.jsonl', output / 'scene_plan.jsonl')
    shutil.copyfile(SOURCE / 'assets.jsonl', output / 'assets.jsonl')
    (output / 'data.yaml').write_text(f'path: "{output.as_posix()}"\ntrain: images\nnames:\n  0: firearm\n  1: cold_weapon\n', encoding='utf-8')
    report['unselected_copied'] = copied
    report['dataset_size'] = len(results) + copied
    write_json(output / 'augmentation_report.json', report)
    print(f'Created 3,000-scene dataset: {len(selected)} augmented; {3000-len(selected)} copied without checks.', flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'Error: {exc}', file=sys.stderr, flush=True)
        sys.exit(1)
