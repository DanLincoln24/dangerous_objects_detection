"""Mask-aware scene renderer; deterministic per scene and resumable."""
import hashlib
import json
import math
import random
from pathlib import Path

from PIL import Image, ImageChops, ImageFilter, ImageOps

SIZE = (1280, 1024)
LARGE = {'book', 'laptop', 'handbag', 'backpack', 'keyboard', 'computer keyboard', 'pillow'}
SIZE_RANGES = {'target': [.14, .28], 'large_negative': [.18, .30], 'negative': [.07, .18]}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def fit(image, resample):
    # ImageOps.fit applies precisely the same resize/crop geometry to associated masks.
    return ImageOps.fit(image, SIZE, method=resample, centering=(.5, .5))


def binary(image):
    return image.point(lambda x: 255 if x else 0)


def pixels(mask):
    return mask.histogram()[255]


def transform(asset, length, angle, factor):
    im = Image.open(asset['_path']).convert('RGBA')
    length *= factor
    scale = length / max(im.size)
    im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.Resampling.LANCZOS)
    im = im.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
    alpha = im.getchannel('A')
    bbox = alpha.getbbox()
    if not bbox:
        raise ValueError(f'empty transformed mask: {asset["id"]}')
    im = im.crop(bbox)
    mask = binary(im.getchannel('A'))
    return {'asset': asset, 'image': im, 'mask': mask, 'area': pixels(mask),
            'scale': scale, 'angle': angle, 'length_px': length}


def overlap(a, apos, b, bpos):
    x0, y0 = max(apos[0], bpos[0]), max(apos[1], bpos[1])
    x1, y1 = min(apos[0] + a.width, bpos[0] + b.width), min(apos[1] + a.height, bpos[1] + b.height)
    if x0 >= x1 or y0 >= y1:
        return 0
    aa = a.crop((x0-apos[0], y0-apos[1], x1-apos[0], y1-apos[1]))
    bb = b.crop((x0-bpos[0], y0-bpos[1], x1-bpos[0], y1-bpos[1]))
    return pixels(ImageChops.multiply(aa, bb))


def allowed_area(background):
    allowed = Image.new('L', SIZE, 255)
    if background.get('table_mask_path'):
        allowed = binary(fit(Image.open(background['table_mask_path']).convert('L'), Image.Resampling.NEAREST))
    elif background['collection'] == 'polyhaven':
        allowed = Image.new('L', SIZE)
        from PIL import ImageDraw
        ImageDraw.Draw(allowed).rectangle((math.ceil(SIZE[0] * .07), math.ceil(SIZE[1] * .07),
                                           math.floor(SIZE[0] * .93)-1, math.floor(SIZE[1] * .93)-1), fill=255)
    if background.get('occupied_mask_path'):
        occ = binary(fit(Image.open(background['occupied_mask_path']).convert('L'), Image.Resampling.NEAREST))
        allowed = ImageChops.subtract(allowed, occ)
    return allowed


def layout(assets, background, rng):
    allowed = allowed_area(background)
    commons_normal = background['collection'] == 'commons' and not background.get('table_mask_path')
    choices = []
    for asset in assets:
        large = (asset.get('class') or '').lower() in LARGE
        lo, hi = SIZE_RANGES['target' if asset['kind'] != 'negatives' else 'large_negative' if large else 'negative']
        choices.append((asset, rng.uniform(lo, hi) * max(SIZE), rng.uniform(-180, 180)))
    failures = 0
    # Three strict full layouts first, then three relaxed layouts per size.
    for factor in (1.0, .9, .8, .7):
        for attempt in range(6):
            relaxed = failures >= 3
            layers = [transform(a, length, angle, factor) for a, length, angle in choices]
            layers.sort(key=lambda a: a['area'], reverse=True)
            placed = []
            failed = False
            for layer in layers:
                mask = layer['mask']
                w, h = mask.size
                if w > SIZE[0] or h > SIZE[1]:
                    failed = True
                    break
                # Expanded mask implements four pixels of separation in the strict pass.
                expanded = ImageOps.expand(mask, border=4).filter(ImageFilter.MaxFilter(9)) if not relaxed else None
                for _ in range(20):
                    if commons_normal:
                        cx = rng.gauss(.5 * SIZE[0], .18 * SIZE[0])
                        while not .1 * SIZE[0] <= cx <= .9 * SIZE[0]:
                            cx = rng.gauss(.5 * SIZE[0], .18 * SIZE[0])
                        cy = rng.gauss(.5 * SIZE[1], .18 * SIZE[1])
                        while not .1 * SIZE[1] <= cy <= .9 * SIZE[1]:
                            cy = rng.gauss(.5 * SIZE[1], .18 * SIZE[1])
                        x, y = round(cx-w/2), round(cy-h/2)
                    else:
                        x, y = rng.randint(0, SIZE[0]-w), rng.randint(0, SIZE[1]-h)
                    if x < 0 or y < 0 or x+w > SIZE[0] or y+h > SIZE[1]:
                        continue
                    if ImageChops.subtract(mask, allowed.crop((x, y, x+w, y+h))).getbbox():
                        continue
                    intersections = []
                    for prev in placed:
                        n = overlap(mask if relaxed else expanded, (x, y) if relaxed else (x-4, y-4),
                                    prev['mask'], prev['xy'])
                        if n:
                            intersections.append((prev, n))
                    if intersections and not relaxed:
                        continue
                    if intersections:
                        if layer['asset']['kind'] != 'negatives' or any(p['asset']['kind'] != 'negatives' for p, _ in intersections):
                            continue
                        if sum(n for _, n in intersections) > .05 * layer['area']:
                            continue
                        if any(p['overlap'] + n > .05 * p['area'] for p, n in intersections):
                            continue
                    layer['xy'] = (x, y)
                    layer['overlap'] = sum(n for _, n in intersections)
                    for prev, n in intersections:
                        prev['overlap'] += n
                    placed.append(layer)
                    break
                else:
                    failed = True
                    break
            if not failed:
                return placed, {'size_factor': factor, 'previous_failed_layouts': failures,
                                'overlap_allowed': relaxed}
            failures += 1
    raise RuntimeError('No valid placement after all layouts and scale reductions')


def render_scene(scene, assets, root, seed, retry=0):
    # The first attempt remains stable; only an uncommitted failed scene receives
    # a new deterministic stream on the next invocation.
    key = f'{seed}:{scene["id"]}' + (f':retry:{retry}' if retry else '')
    rng = random.Random(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big'))
    bg = assets[scene['background_id']]
    with Image.open(bg['_path']) as im:
        canvas = fit(ImageOps.exif_transpose(im).convert('RGB'), Image.Resampling.LANCZOS).convert('RGBA')
    layers, layout_meta = layout([assets[scene['target_id']]] + [assets[x] for x in scene['negative_ids']], bg, rng)
    target_mask = Image.new('L', SIZE)
    bbox = label = None
    metadata = []
    for order, layer in enumerate(layers):
        x, y = layer['xy']
        alpha = layer['image'].getchannel('A')
        blur = rng.uniform(3, 6)
        opacity = rng.uniform(.12, .23)
        offset = (rng.randint(2, 5), rng.randint(3, 7))
        pad = math.ceil(blur * 4)
        shadow = ImageOps.expand(alpha, border=pad).filter(ImageFilter.GaussianBlur(blur)).point(lambda v: round(v * opacity))
        ink = Image.new('RGBA', shadow.size, (0, 0, 0, 0))
        ink.putalpha(shadow)
        canvas.alpha_composite(ink, (x + offset[0] - pad, y + offset[1] - pad))
        canvas.alpha_composite(layer['image'], (x, y))
        if layer['asset']['kind'] != 'negatives':
            target_mask.paste(layer['mask'], (x, y))
            bbox = target_mask.getbbox()
            if not bbox:
                raise ValueError('Target mask empty')
            x0,y0,x1,y1 = bbox
            label = f'{scene["class_id"]} {(x0+x1)/(2*SIZE[0]):.10f} {(y0+y1)/(2*SIZE[1]):.10f} {(x1-x0)/SIZE[0]:.10f} {(y1-y0)/SIZE[1]:.10f}\n'
        metadata.append({'asset_id': layer['asset']['id'], 'kind': layer['asset']['kind'], 'xy': [x,y],
                         'dimensions': list(layer['image'].size), 'scale': layer['scale'], 'angle_deg': layer['angle'],
                         'length_px': layer['length_px'], 'mask_area': layer['area'], 'overlap_pixels': layer['overlap'],
                         'layer_order': order, 'shadow_blur': blur, 'shadow_opacity': opacity, 'shadow_offset': offset})
    if bbox is None:
        raise ValueError('Target mask empty')
    result = {'scene': scene, 'layout': layout_meta, 'layers': metadata, 'target_bbox_xyxy_exclusive': bbox}
    if retry:
        result['retry'] = retry
    return canvas.convert('RGB'), target_mask, label, result
