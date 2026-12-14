import csv
import json
from pathlib import Path
from collections import Counter
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import compositing
import prepare_compositing_assets as prepare
from compositing_plan import make_plan


class CompositingTests(unittest.TestCase):
    def test_removed_mask_and_moved_background(self):
        project = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(dir=project) as tmp:
            root = Path(tmp)
            source = root / 'data/source_assets'
            dest = root / 'data/compositing_assets'
            for name in ('backgrounds/commons/originals', 'backgrounds/polyhaven/diffuse_1k',
                         'one_time/openimages/images', 'one_time/openimages/masks'):
                (source / name).mkdir(parents=True)
            Image.new('RGB', (32,32), 'brown').save(source / 'backgrounds/commons/originals/a.png')
            Image.new('RGB', (32,32), 'tan').save(source / 'backgrounds/polyhaven/diffuse_1k/b.png')
            (source / 'backgrounds/commons/masks').mkdir()
            Image.new('L', (32,32), 255).save(source / 'backgrounds/commons/masks/a.table_mask.png')
            Image.new('L', (10,10), 255).save(source / 'backgrounds/commons/masks/a.occupied_mask.png')
            image = source / 'one_time/openimages/images/item.png'
            mask = source / 'one_time/openimages/masks/item.png'
            Image.new('RGB', (32,32), 'red').save(image)
            alpha = Image.new('L', (32,32))
            ImageDraw.Draw(alpha).rectangle((5,5,20,20), fill=255)
            alpha.save(mask)
            with (source / 'one_time/openimages/registry.csv').open('w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=['source_id','image_path','mask_path','status','class'])
                writer.writeheader()
                writer.writerow({'source_id':'a', 'image_path': image.relative_to(root).as_posix(),
                                 'mask_path': mask.relative_to(root).as_posix(), 'status':'accepted', 'class':'book'})
            with patch.object(prepare, 'ROOT', root), patch.object(prepare, 'SOURCE', source), patch.object(prepare, 'DEST', dest):
                prepare.main()
                manifest = dest / 'manifests/assets.jsonl'
                rows = compositing.load_jsonl(manifest)
                self.assertEqual(sum(r['kind'] == 'negatives' for r in rows), 1)
                bg = next(r for r in rows if r['kind'] == 'background')
                self.assertIn('table_mask', bg)
                self.assertNotIn('occupied_mask', bg)
                report = json.loads((dest / 'manifests/preparation_report.json').read_text(encoding='utf-8'))
                self.assertTrue(any('mask dimensions differ' in x['reason'] for x in report['excluded']))
                original = root / bg['path']
                moved = original.parent / 'renamed.png'
                original.rename(moved)
                with patch.object(compositing, 'ROOT', root), patch.object(compositing, 'CATALOG', manifest):
                    loaded, _ = compositing.catalog()
                    self.assertEqual(next(r for r in loaded if r['id'] == bg['id'])['_path'], moved)
                mask.unlink()
                with patch.object(compositing, 'ROOT', root), patch.object(compositing, 'CATALOG', manifest):
                    with self.assertRaisesRegex(ValueError, 'Source missing or changed'):
                        compositing.catalog()
                prepare.main()
                rows = compositing.load_jsonl(manifest)
                self.assertFalse(any(r['kind'] == 'negatives' for r in rows))
                report = json.loads((dest / 'manifests/preparation_report.json').read_text(encoding='utf-8'))
                self.assertTrue(any(x['reason'] == 'missing mask' for x in report['excluded']))
                self.assertFalse(mask.exists())

    def test_balanced_deterministic_plan_and_diversity(self):
        assets = ([{'id': f'n{i}', 'kind':'negatives'} for i in range(12)] +
                  [{'id': f'f{i}', 'kind':'firearm'} for i in range(2)] +
                  [{'id': f'k{i}', 'kind':'cold_weapon'} for i in range(2)] +
                  [{'id': f'b{i}', 'kind':'background'} for i in range(3)])
        scenes, report = make_plan(assets, 20, 47, swaps=1000)
        self.assertEqual(scenes, make_plan(assets, 20, 47, swaps=1000)[0])
        self.assertEqual({(s['class_id'], len(s['negative_ids'])) for s in scenes}, {(0,5),(0,6),(1,5),(1,6)})
        self.assertTrue(all(len(set(s['negative_ids'])) == len(s['negative_ids']) for s in scenes))
        self.assertLessEqual(max(report['negative_frequencies'].values()) - min(report['negative_frequencies'].values()), 1)
        self.assertEqual(set(report['combination_repeats']), {'2','3','4','5','6'})

    def test_repeated_full_sets_have_no_simple_repair(self):
        for n in (6, 7, 8):
            assets = ([{'id': f'n{i}', 'kind':'negatives'} for i in range(n)] +
                      [{'id': 'f', 'kind':'firearm'}, {'id': 'k', 'kind':'cold_weapon'},
                       {'id': 'b', 'kind':'background'}])
            scenes, report = make_plan(assets, 20, 47, swaps=200)
            full = Counter(tuple(sorted(s['negative_ids'])) for s in scenes)
            for scene in scenes:
                a = scene['negative_ids']
                ka = tuple(sorted(a))
                if full[ka] < 2:
                    continue
                for other in scenes:
                    if other is scene:
                        continue
                    b = other['negative_ids']
                    kb = tuple(sorted(b))
                    for ia, va in enumerate(a):
                        if va in b:
                            continue
                        for ib, vb in enumerate(b):
                            if vb in a:
                                continue
                            na, nb = a.copy(), b.copy()
                            na[ia], nb[ib] = vb, va
                            changes = Counter((tuple(sorted(na)), tuple(sorted(nb))))
                            changes.subtract((ka, kb))
                            delta = sum(max(0, full[k]+d-1)-max(0, full[k]-1) for k,d in changes.items())
                            self.assertGreaterEqual(delta, 0, (n, report))


if __name__ == '__main__':
    unittest.main()
