"""Build a reproducible manifest of currently available compositing assets."""
import csv
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/source_assets'
DEST = ROOT / 'data/compositing_assets'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def rel(path):
    return path.relative_to(ROOT).as_posix()


def main():
    records, excluded, duplicates = [], [], []
    seen = {}
    source_hashes = {}
    def cached_digest(path):
        if path not in source_hashes:
            source_hashes[path] = digest(path)
        return source_hashes[path]
    for collection, sub in [('commons', 'originals'), ('polyhaven', 'diffuse_1k')]:
        folder = SOURCE / 'backgrounds' / collection / sub
        for image in sorted(folder.iterdir()):
            if not image.is_file():
                continue
            try:
                with Image.open(image) as im:
                    im.load()
                sha = digest(image)
                if sha in seen:
                    duplicates.append({'source': rel(image), 'duplicate_of': seen[sha]})
                    continue
                target = DEST / 'backgrounds' / collection / image.name
                target.parent.mkdir(parents=True, exist_ok=True)
                scratch = target.with_name(target.name + '.part')
                shutil.copy2(image, scratch)
                os.replace(scratch, target)
                asset_id = 'bg_' + sha[:20]
                seen[sha] = asset_id
                entry = {'id': asset_id, 'kind': 'background', 'collection': collection,
                         'path': rel(target), 'source_image': rel(image), 'sha256': sha}
                for mask_type in ('table_mask', 'occupied_mask'):
                    candidate = SOURCE / 'backgrounds' / collection / 'masks' / (image.stem + '.' + mask_type + '.png')
                    if candidate.is_file():
                        try:
                            with Image.open(image) as orig, Image.open(candidate) as mask:
                                mask.load()
                                if mask.size != ImageOps.exif_transpose(orig).size:
                                    raise ValueError('mask dimensions differ from EXIF-oriented background')
                            entry[mask_type] = rel(candidate)
                            entry[mask_type + '_sha256'] = cached_digest(candidate)
                        except Exception as e:
                            excluded.append({'source': rel(candidate), 'reason': str(e)})
                records.append(entry)
            except Exception as e:
                excluded.append({'source': rel(image), 'reason': str(e)})

    # Read source-specific registries: the consolidated registry can contain stale plans.
    groups = [('one_time/openimages', 'negatives'), ('one_time/pngimg', 'negatives'),
              ('reusable/coco', 'negatives'), ('reusable/lvis', 'negatives'),
              ('handgun/openimages', 'firearm'), ('handgun/commons', 'firearm'),
              ('knife/openimages', 'cold_weapon'), ('knife/commons', 'cold_weapon')]
    for folder, kind in groups:
        registry = SOURCE / folder / 'registry.csv'
        if not registry.exists():
            continue
        with registry.open(encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            image = ROOT / row.get('image_path', '')
            mask_name = row.get('mask_path', '')
            mask = ROOT / mask_name if mask_name else None
            # Ignore never-downloaded plans; report missing masks when the photo exists.
            if not image.is_file():
                continue
            if row.get('status', '').lower() in {'rejected', 'duplicate', 'duplicate_exact', 'invalid'}:
                excluded.append({'source': rel(image), 'reason': 'registry status: ' + row['status']})
                continue
            if mask and not mask.is_file():
                excluded.append({'source': rel(image), 'mask': mask_name, 'reason': 'missing mask'})
                continue
            try:
                with Image.open(image) as photo:
                    photo.load()
                    if mask:
                        with Image.open(mask) as raster:
                            alpha = raster.convert('L')
                        variants = [ImageOps.exif_transpose(photo), photo.copy()]
                        rotation = float(row.get('rotation') or 0)
                        if rotation:
                            variants.insert(0, photo.rotate(rotation, expand=True))
                        ratio = alpha.width / alpha.height
                        chosen = min(variants, key=lambda x: abs(x.width / x.height / ratio - 1))
                        if abs(chosen.width / chosen.height / ratio - 1) > .02:
                            raise ValueError('incompatible photo and mask aspect ratios')
                        rgba = chosen.convert('RGBA')
                        rgba.putalpha(alpha.resize(rgba.size, Image.Resampling.NEAREST))
                    else:
                        rgba = ImageOps.exif_transpose(photo).convert('RGBA')
                        if rgba.getchannel('A').getextrema()[0] == 255:
                            raise ValueError('missing mask and embedded transparency')
                bbox = rgba.getchannel('A').getbbox()
                if not bbox:
                    raise ValueError('empty mask')
                rgba = ImageOps.expand(rgba.crop(bbox), border=1, fill=(0, 0, 0, 0))
                if rgba.getchannel('A').getextrema() != (0, 255):
                    raise ValueError('mask lacks transparent or opaque pixels')
                content_hash = hashlib.sha256(rgba.tobytes() + str(rgba.size).encode()).hexdigest()
                if content_hash in seen:
                    duplicates.append({'source': rel(image), 'mask': mask_name, 'duplicate_of': seen[content_hash]})
                    continue
                asset_id = kind + '_' + content_hash[:20]
                target = DEST / 'objects' / kind / (asset_id + '.png')
                target.parent.mkdir(parents=True, exist_ok=True)
                scratch = target.with_name(target.name + '.part')
                rgba.save(scratch, format='PNG')
                os.replace(scratch, target)
                seen[content_hash] = asset_id
                records.append({'id': asset_id, 'kind': kind, 'path': rel(target),
                                'source_image': rel(image), 'source_mask': mask_name or None,
                                'source_image_sha256': cached_digest(image),
                                'source_mask_sha256': cached_digest(mask) if mask else None,
                                'source': folder, 'source_id': row.get('source_id'),
                                'class': row.get('class'), 'license': row.get('license'),
                                'source_url': row.get('source_url'), 'sha256': digest(target)})
            except Exception as e:
                excluded.append({'source': rel(image), 'mask': mask_name or None, 'reason': str(e)})

    manifests = DEST / 'manifests'
    manifests.mkdir(parents=True, exist_ok=True)
    scratch = manifests / 'assets.jsonl.part'
    with scratch.open('w', encoding='utf-8', newline='\n') as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
    os.replace(scratch, manifests / 'assets.jsonl')
    report = {'counts': dict(Counter(r['kind'] if r['kind'] != 'background' else r['collection'] for r in records)),
              'excluded_count': len(excluded), 'duplicate_count': len(duplicates),
              'excluded': excluded, 'duplicates': duplicates, 'stanford_enabled': False}
    scratch = manifests / 'preparation_report.json.part'
    scratch.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(scratch, manifests / 'preparation_report.json')
    print(json.dumps({k: v for k, v in report.items() if k not in ('excluded', 'duplicates')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
