"""Prepare assets, schedule scenes, and render reproducible YOLO datasets."""
import argparse
from collections import Counter
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

from PIL import Image, ImageChops, ImageFilter, ImageOps

from compositing_plan import make_plan, write_jsonl
from compositing_render import render_scene, sha, SIZE_RANGES, SIZE, allowed_area, binary, overlap, pixels

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / 'data/compositing_assets/manifests/assets.jsonl'
VERSION = 1
_WORKER_ASSETS = None


def _init_worker(assets):
    global _WORKER_ASSETS
    _WORKER_ASSETS = assets


def _worker_render(scene, seed, retry):
    return render_scene(scene, _WORKER_ASSETS, ROOT, seed, retry)


def render_queue(scenes, assets, seed, retries, workers):
    if workers == 1:
        for scene in scenes:
            yield scene, None
        return
    iterator = iter(scenes)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(assets,)) as pool:
        pending = deque()
        def submit():
            try:
                scene = next(iterator)
            except StopIteration:
                return False
            pending.append((scene, pool.submit(_worker_render, scene, seed, retries.get(scene['id'], 0))))
            return True
        for _ in range(workers * 2):
            if not submit():
                break
        while pending:
            yield pending.popleft()
            submit()


def load_jsonl(path):
    with path.open(encoding='utf-8-sig') as f:
        return [json.loads(line) for line in f if line.strip()]


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.part')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    os.replace(temp, path)


def catalog():
    if not CATALOG.is_file():
        raise ValueError('Asset catalog missing; run --stage prepare first')
    rows = load_jsonl(CATALOG)
    ids = set()
    moved = None
    verified = {}
    def checked(path, expected):
        if path not in verified:
            verified[path] = sha(path)
        return verified[path] == expected
    for row in rows:
        if row['id'] in ids:
            raise ValueError('Duplicate asset ID: ' + row['id'])
        ids.add(row['id'])
        p = ROOT / row['path']
        if not p.is_file() and row['kind'] == 'background':
            if moved is None:
                moved = {}
                for candidate in (ROOT / 'data/compositing_assets/backgrounds').rglob('*'):
                    if candidate.is_file():
                        moved[sha(candidate)] = candidate
            p = moved.get(row['sha256'], p)
        if not p.is_file() or not checked(p, row['sha256']):
            raise ValueError(f'Asset missing or changed: {p}; rerun prepare and create a new plan')
        row['_path'] = p
        for field in ('source_image', 'source_mask'):
            value, expected = row.get(field), row.get(field + '_sha256')
            if value and expected:
                src = ROOT / value
                if not src.is_file() or not checked(src, expected):
                    raise ValueError(f'Source missing or changed: {src}; rerun prepare and create a new plan')
        for name in ('table_mask', 'occupied_mask'):
            if row.get(name):
                p = ROOT / row[name]
                if not p.is_file() or not checked(p, row[name + '_sha256']):
                    raise ValueError(f'Background mask missing or changed: {p}')
                row[name + '_path'] = p
    return rows, sha(CATALOG)


def config(count, seed, asset_hash):
    code = [ROOT / 'src' / name for name in ('compositing.py', 'compositing_plan.py', 'compositing_render.py')]
    return {'version': VERSION, 'count': count, 'seed': seed, 'size': [1280,1024], 'size_ranges': SIZE_RANGES,
            'assets_sha256': asset_hash, 'code_sha256': {p.name: sha(p) for p in code}}


def create_plan(out, rows, cfg, resume):
    out.mkdir(parents=True, exist_ok=True)
    settings = out / 'config.json'
    if settings.exists():
        old = json.loads(settings.read_text(encoding='utf-8'))
        if old != cfg:
            raise ValueError('Output configuration or asset catalog changed; select a new output directory')
        if resume and (out / 'scene_plan.jsonl').is_file():
            return
        if (out / 'journal.jsonl').exists():
            raise ValueError('Output already contains scenes; use --resume or a new output directory')
    print(f'Planning {cfg["count"]} scenes ...', flush=True)
    scenes, report = make_plan(rows, cfg['count'], cfg['seed'])
    temp = out / 'scene_plan.jsonl.part'
    write_jsonl(temp, scenes)
    os.replace(temp, out / 'scene_plan.jsonl')
    shutil.copyfile(CATALOG, out / 'assets.jsonl')
    save_json(out / 'planning_report.json', report)
    save_json(out / 'plan_lock.json', {'scene_plan_sha256': sha(out / 'scene_plan.jsonl'),
                                       'planning_report_sha256': sha(out / 'planning_report.json')})
    save_json(settings, cfg)
    (out / 'data.yaml').write_text(f'path: "{out.as_posix()}"\ntrain: images\nnames:\n  0: firearm\n  1: cold_weapon\n', encoding='utf-8')


def valid_journal(out):
    done = {}
    journal = out / 'journal.jsonl'
    if not journal.exists():
        return done
    with journal.open('rb+') as f:
        while True:
            start = f.tell()
            line = f.readline()
            if not line:
                break
            try:
                row = json.loads(line)
                done[row['id']] = row['files']
            except (ValueError, KeyError, UnicodeDecodeError):
                if f.read(1):
                    raise ValueError('Journal contains a corrupt record before its end')
                # Remove a torn trailing write before any new records are appended.
                f.truncate(start)
                break
            if not line.endswith(b'\n'):
                # Even a complete JSON record needs its delimiter before appending.
                f.write(b'\n')
    result = {}
    for sid, files in done.items():
        if len(files) == 4 and all((out / p).is_file() and sha(out / p) == digest for p, digest in files.items()):
            result[sid] = files
    return result


def render(out, rows, cfg, resume, workers=1):
    settings = out / 'config.json'
    if not settings.is_file() or json.loads(settings.read_text(encoding='utf-8')) != cfg:
        raise ValueError('Plan configuration does not match; use --stage plan with a new output directory')
    if not (out / 'assets.jsonl').is_file() or sha(out / 'assets.jsonl') != cfg['assets_sha256']:
        raise ValueError('Output asset manifest does not match the plan')
    lock = json.loads((out / 'plan_lock.json').read_text(encoding='utf-8'))
    if sha(out / 'scene_plan.jsonl') != lock['scene_plan_sha256'] or sha(out / 'planning_report.json') != lock['planning_report_sha256']:
        raise ValueError('Scene plan or planning report changed since planning')
    scenes = load_jsonl(out / 'scene_plan.jsonl')
    if len(scenes) != cfg['count'] or len({s['id'] for s in scenes}) != len(scenes):
        raise ValueError('Invalid or incomplete scene plan')
    existing = valid_journal(out)
    if existing and not resume:
        raise ValueError('Scenes already exist; pass --resume')
    assets = {x['id']: x for x in rows}
    for directory in ('images', 'labels', 'target_masks', 'metadata'):
        (out / directory).mkdir(exist_ok=True)
    retry_file = out / 'failed_attempts.json'
    retries = json.loads(retry_file.read_text(encoding='utf-8')) if retry_file.exists() else {}
    history_file = out / 'failure_history.jsonl'
    history = load_jsonl(history_file) if history_file.exists() else []
    errors = []
    remaining = [scene for scene in scenes if scene['id'] not in existing]
    for scene, future in render_queue(remaining, assets, cfg['seed'], retries, workers):
        sid = scene['id']
        try:
            image, mask, label, metadata = (future.result() if future is not None else
                                           render_scene(scene, assets, ROOT, cfg['seed'], retries.get(sid, 0)))
            paths = [f'images/{sid}.jpg', f'labels/{sid}.txt', f'target_masks/{sid}.png', f'metadata/{sid}.json']
            with tempfile.TemporaryDirectory(prefix=f'.{sid}_', dir=out) as tmp:
                temp = Path(tmp)
                image.save(temp / 'image.jpg', format='JPEG', quality=95, subsampling=0)
                (temp / 'label.txt').write_text(label, encoding='utf-8')
                mask.save(temp / 'mask.png', format='PNG')
                (temp / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
                for source, dest in zip(('image.jpg','label.txt','mask.png','metadata.json'), paths):
                    os.replace(temp / source, out / dest)
            file_hashes = {p: sha(out / p) for p in paths}
            with (out / 'journal.jsonl').open('a', encoding='utf-8', newline='\n') as journal:
                journal.write(json.dumps({'id': sid, 'files': file_hashes}, sort_keys=True) + '\n')
                journal.flush()
                os.fsync(journal.fileno())
            existing[sid] = file_hashes
        except Exception as exc:
            retries[sid] = retries.get(sid, 0) + 1
            save_json(retry_file, retries)
            error = {'scene_id': sid, 'attempt': retries[sid], 'error': repr(exc)}
            errors.append(error)
            history.append(error)
            with history_file.open('a', encoding='utf-8', newline='\n') as f:
                f.write(json.dumps(error, ensure_ascii=False) + '\n')
                f.flush()
                os.fsync(f.fileno())
            save_json(out / 'generation_report.json', {'config': cfg, 'completed': len(existing), 'errors': errors,
                                                        'failure_history': history})
            raise
        if len(existing) % 100 == 0 or len(existing) == len(scenes):
            print(f'Rendered {len(existing)}/{len(scenes)}', flush=True)
    stats = {'classes': dict(Counter(str(s['class_id']) for s in scenes)),
             'class_and_negative_count': dict(Counter(f'{s["class_id"]}:{len(s["negative_ids"])}' for s in scenes))}
    report = {'config': cfg, 'completed': len(existing), 'errors': errors, 'failure_history': history, 'scene_counts': stats,
              'planning': json.loads((out / 'planning_report.json').read_text(encoding='utf-8'))}
    save_json(out / 'generation_report.json', report)


def check(out, count):
    scenes = load_jsonl(out / 'scene_plan.jsonl')
    if len(valid_journal(out)) != count or len(scenes) != count:
        raise ValueError('Pilot is not complete')
    ids = {s['id'] for s in scenes}
    for folder, suffix in (('images','.jpg'),('labels','.txt'),('target_masks','.png'),('metadata','.json')):
        present = {p.stem for p in (out / folder).glob('*' + suffix)}
        if present != ids:
            raise ValueError(f'File set in {folder} does not match the scene plan')
    cfg = json.loads((out / 'config.json').read_text(encoding='utf-8'))
    rows, asset_hash = catalog()
    if config(count, cfg['seed'], asset_hash) != cfg or sha(out / 'assets.jsonl') != asset_hash:
        raise ValueError('Catalog or configuration changed')
    lock = json.loads((out / 'plan_lock.json').read_text(encoding='utf-8'))
    if sha(out / 'scene_plan.jsonl') != lock['scene_plan_sha256'] or sha(out / 'planning_report.json') != lock['planning_report_sha256']:
        raise ValueError('Plan or planning report changed')
    assets = {r['id']: r for r in rows}
    negative_ids = {r['id'] for r in rows if r['kind'] == 'negatives'}
    neg_counts, target_counts, bg_counts, bg_classes = Counter(), Counter(), Counter(), Counter()
    class_counts = Counter()
    for scene in scenes:
        sid = scene['id']
        cls = scene['class_id']
        expected_kind = ('firearm', 'cold_weapon')[cls]
        if assets[scene['target_id']]['kind'] != expected_kind:
            raise ValueError(f'Wrong target class: {sid}')
        negs = scene['negative_ids']
        if len(negs) not in (5,6) or len(set(negs)) != len(negs) or not set(negs) <= negative_ids:
            raise ValueError(f'Invalid ordinary object set: {sid}')
        neg_counts.update(negs)
        target_counts[scene['target_id']] += 1
        bg_counts[scene['background_id']] += 1
        bg_classes[(scene['background_id'], cls)] += 1
        class_counts[(cls, len(negs))] += 1
        with Image.open(out / 'images' / (sid + '.jpg')) as im:
            im.load()
            if im.size != SIZE or im.format != 'JPEG':
                raise ValueError(f'Invalid image: {sid}')
        with Image.open(out / 'target_masks' / (sid + '.png')) as im:
            im.load()
            saved_mask = im.convert('L')
            bbox = im.getbbox()
        if not bbox:
            raise ValueError(f'Empty target mask: {sid}')
        parts = (out / 'labels' / (sid + '.txt')).read_text().split()
        x0,y0,x1,y1 = bbox
        expected = [(x0+x1)/2560, (y0+y1)/2048, (x1-x0)/1280, (y1-y0)/1024]
        if int(parts[0]) != scene['class_id'] or any(abs(float(a)-b) > 1e-9 for a,b in zip(parts[1:], expected)):
            raise ValueError(f'YOLO label differs from target mask: {sid}')
        meta = json.loads((out / 'metadata' / (sid + '.json')).read_text(encoding='utf-8'))
        if meta['scene'] != scene or len(meta['layers']) != len(negs) + 1:
            raise ValueError(f'Metadata does not match plan: {sid}')
        if {x['asset_id'] for x in meta['layers']} != set(negs + [scene['target_id']]):
            raise ValueError(f'Layer IDs do not match plan: {sid}')
        allowed = allowed_area(assets[scene['background_id']])
        placed = []
        for order, layer in enumerate(meta['layers']):
            asset = assets[layer['asset_id']]
            with Image.open(asset['_path']) as orig:
                im = orig.convert('RGBA')
            scale = layer['scale']
            im = im.resize((max(1, round(im.width*scale)), max(1, round(im.height*scale))), Image.Resampling.LANCZOS)
            im = im.rotate(layer['angle_deg'], resample=Image.Resampling.BICUBIC, expand=True)
            im = im.crop(im.getchannel('A').getbbox())
            mask = binary(im.getchannel('A'))
            area, (x,y) = pixels(mask), layer['xy']
            if layer['layer_order'] != order or area != layer['mask_area'] or list(mask.size) != layer['dimensions']:
                raise ValueError(f'Layer transform mismatch: {sid}')
            if x < 0 or y < 0 or x + mask.width > SIZE[0] or y + mask.height > SIZE[1]:
                raise ValueError(f'Layer outside frame: {sid}')
            if ImageChops.subtract(mask, allowed.crop((x,y,x+mask.width,y+mask.height))).getbbox():
                raise ValueError(f'Layer outside permitted background: {sid}')
            hits = 0
            for other in placed:
                n = overlap(mask, (x,y), other['mask'], other['xy'])
                if n and (asset['kind'] != 'negatives' or other['kind'] != 'negatives'):
                    raise ValueError(f'Target overlaps another object: {sid}')
                if not meta['layout']['overlap_allowed']:
                    expanded = ImageOps.expand(mask, border=4).filter(ImageFilter.MaxFilter(9))
                    if overlap(expanded, (x-4,y-4), other['mask'], other['xy']):
                        raise ValueError(f'Insufficient gap: {sid}')
                hits += n
                other['hits'] += n
            placed.append({'mask': mask, 'xy': (x,y), 'area': area, 'hits': hits, 'kind': asset['kind'], 'meta': layer})
            if asset['kind'] != 'negatives':
                frame = Image.new('L', SIZE)
                frame.paste(mask, (x,y))
                if ImageChops.difference(frame, saved_mask).getbbox():
                    raise ValueError(f'Saved target mask differs from transformed source: {sid}')
        for layer in placed:
            if layer['hits'] != layer['meta']['overlap_pixels'] or layer['hits'] > .05 * layer['area']:
                raise ValueError(f'Overlap exceeds allowance or metadata differs: {sid}')
        if any(placed[i]['area'] < placed[i+1]['area'] for i in range(len(placed)-1)):
            raise ValueError(f'Incorrect placement order: {sid}')
    if any(class_counts[(cls,n)] != count//4 for cls in (0,1) for n in (5,6)):
        raise ValueError('Class or ordinary-object-count balance is incorrect')
    counts = [neg_counts[x] for x in negative_ids]
    if max(counts) - min(counts) > 1:
        raise ValueError('Ordinary object frequencies differ by more than one')
    for kind in ('firearm','cold_weapon'):
        counts = [target_counts[r['id']] for r in rows if r['kind'] == kind]
        if max(counts) - min(counts) > 1:
            raise ValueError(f'Target frequencies not balanced: {kind}')
    backgrounds = [r['id'] for r in rows if r['kind'] == 'background']
    counts = [bg_counts[x] for x in backgrounds]
    if max(counts) - min(counts) > 1 or any(abs(bg_classes[(x,0)]-bg_classes[(x,1)]) > 1 for x in backgrounds):
        raise ValueError('Background frequencies or class balance are incorrect')
    print(f'Validated {count} committed scenes, quotas, geometry and target labels', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stage', choices=['all','prepare','plan','render','check'], default='all')
    p.add_argument('--seed', type=int, default=47)
    p.add_argument('--count', type=int, default=3000)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--workers', type=int, default=min(4, os.cpu_count() or 1))
    p.add_argument('--output', type=Path, default=ROOT / 'data/generated/synthetic_3000')
    args = p.parse_args()
    if args.workers < 1:
        p.error('--workers must be at least one')
    out = args.output.resolve()
    if args.stage in ('prepare', 'all'):
        import prepare_compositing_assets
        prepare_compositing_assets.main()
        if args.stage == 'prepare':
            return
    if args.stage == 'check':
        check(out, args.count)
        return
    rows, asset_hash = catalog()
    cfg = config(args.count, args.seed, asset_hash)
    if args.stage == 'all' and args.count != 20:
        pilot = out.parent / (out.name + '_pilot_20')
        pcfg = config(20, args.seed, asset_hash)
        create_plan(pilot, rows, pcfg, args.resume)
        render(pilot, rows, pcfg, args.resume, args.workers)
        check(pilot, 20)
    if args.stage in ('all','plan'):
        create_plan(out, rows, cfg, args.resume)
    if args.stage in ('all','render'):
        if args.stage == 'render' and args.count > 20:
            pilot = out.parent / (out.name + '_pilot_20')
            if not (pilot / 'config.json').is_file():
                raise ValueError(f'Complete and validate a 20-scene pilot first: {pilot}')
            pilot_config = json.loads((pilot / 'config.json').read_text(encoding='utf-8'))
            if pilot_config != config(20, args.seed, asset_hash):
                raise ValueError('Pilot configuration does not match this run')
            check(pilot, 20)
        render(out, rows, cfg, args.resume, args.workers)
        check(out, args.count)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print(f'Error: {error}', file=sys.stderr, flush=True)
        sys.exit(1)
