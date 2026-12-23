"""Подготовить локальную копию данных и списки пяти фолдов."""

import argparse
from collections import defaultdict
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import random
import shutil
import tempfile

import numpy as np
from PIL import Image, ImageFile
import yaml

from training_common import DATA_DIR, SEED, VARIANTS, write_json

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "base": ("data/raw/base_dataset_3000", 3000),
    "manual": ("data/raw/manual_150", 150),
    "synthetic": ("data/generated/synthetic_3000", 3000),
}
CLASSES = {0: "firearm", 1: "cold_weapon"}


def index_files(directory, extensions):
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    files = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in extensions:
            if path.stem in files:
                raise ValueError(f"Повтор имени: {files[path.stem]} и {path}")
            files[path.stem] = path
    return files


def read_label(path):
    content = path.read_text(encoding="utf-8-sig")
    classes = set()
    for number, line in enumerate(content.splitlines(), 1):
        if not line.strip():
            continue
        try:
            label, x, y, w, h = line.split()
            label = int(label)
            x, y, w, h = map(float, (x, y, w, h))
            if (label not in CLASSES or not all(map(math.isfinite, (x, y, w, h)))
                    or min(w, h) <= 0 or min(x-w/2, y-h/2) < -1e-6
                    or max(x+w/2, y+h/2) > 1+1e-6):
                raise ValueError
        except ValueError as exc:
            raise ValueError(f"{path}:{number}: некорректная рамка YOLO") from exc
        classes.add(label)
    if len(classes) != 1:
        raise ValueError(f"{path}: ожидался ровно один класс на изображении")
    return content, classes.pop()


def copy_image(source, dest):
    blob = source.read_bytes()
    repair = source.suffix.lower() in {".jpg", ".jpeg"} and not blob.endswith(b"\xff\xd9")
    try:
        ImageFile.LOAD_TRUNCATED_IMAGES = repair
        with Image.open(BytesIO(blob)) as image:
            image.load()
            if repair and image.format == "JPEG":
                image.convert("RGB").save(dest, quality=100, subsampling=0)
            elif repair:
                raise ValueError("расширение JPEG не совпадает с форматом файла")
            else:
                dest.write_bytes(blob)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Не удалось декодировать {source}: {exc}") from exc
    finally:
        ImageFile.LOAD_TRUNCATED_IMAGES = False
    return repair


def prepare(root, destination):
    if destination.exists():
        raise FileExistsError(f"Папка уже существует: {destination}. Используйте её или укажите новую.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "prepared"
        records, repairs = defaultdict(list), []
        fingerprint = hashlib.sha256()
        for dataset, (relative, expected) in SOURCES.items():
            images = index_files(root / relative / "images", {".jpg", ".jpeg", ".png"})
            labels = index_files(root / relative / "labels", {".txt"})
            for sid in sorted(images.keys() - labels.keys()):
                raise FileNotFoundError(f"Нет метки {root / relative / 'labels' / (sid + '.txt')} для {images[sid]}")
            for sid in sorted(labels.keys() - images.keys()):
                raise FileNotFoundError(f"Нет картинки для {labels[sid]} в {root / relative / 'images'}")
            if len(images) != expected:
                raise ValueError(f"{root / relative}: ожидалось {expected} пар, найдено {len(images)}")
            for index, (sid, source) in enumerate(images.items(), 1):
                image_name = f"{dataset}_{sid}{source.suffix.lower()}"
                target = Path("images") / image_name
                label = Path("labels") / (target.stem + ".txt")
                (stage / target).parent.mkdir(parents=True, exist_ok=True)
                (stage / label).parent.mkdir(parents=True, exist_ok=True)
                content, cls = read_label(labels[sid])
                if copy_image(source, stage / target):
                    repairs.append(str(source.relative_to(root)))
                (stage / label).write_text(content, encoding="utf-8")
                fingerprint.update(json.dumps([target.as_posix(), content]).encode())
                fingerprint.update(hashlib.sha256((stage / target).read_bytes()).digest())
                records[dataset].append((target, cls))
                if index % 500 == 0:
                    print(f"{dataset}: {index}/{expected} пар", flush=True)
            print(f"{dataset}: {len(images)} пар", flush=True)

        base = records["base"]
        outer = {}
        for cls in CLASSES:
            paths = [p for p, label in base if label == cls]
            if len(paths) != 1500:
                raise ValueError(f"База: ожидалось 1500 изображений класса {cls}")
            random.Random(SEED + cls).shuffle(paths)
            outer[cls] = [paths[i:i+300] for i in range(0, len(paths), 300)]
        control = []
        for cls in CLASSES:
            pool = [p for p, label in records["synthetic"] if label == cls]
            control += random.Random(SEED + cls).sample(pool, 75)
        parts = {
            "base": [],
            "manual": [p for p, _ in records["manual"]],
            "synthetic": [p for p, _ in records["synthetic"]],
            "combined": [p for key in ("manual", "synthetic") for p, _ in records[key]],
            "control": control,
            "manual_control": [p for p, _ in records["manual"]] + control,
        }

        for fold in range(1, 6):
            folder = Path(f"fold_{fold:02}")
            (stage / folder).mkdir()
            train, val, test = [], [], []
            for cls, groups in outer.items():
                test += groups[fold-1]
                other = [p for i, group in enumerate(groups, 1) if i != fold for p in group]
                random.Random(SEED + fold * 10 + cls).shuffle(other)
                val += other[:120]
                train += other[120:]

            def save_list(name, paths):
                relative = folder / f"{name}.txt"
                (stage / relative).write_text(
                    "".join(f"{(destination / p).as_posix()}\n" for p in sorted(paths)),
                    encoding="utf-8",
                )
                return relative.as_posix()

            def save_yaml(name, splits):
                (stage / folder / f"{name}.yaml").write_text(
                    yaml.safe_dump({"path": destination.as_posix(), **splits, "names": CLASSES}),
                    encoding="utf-8",
                )

            val_list = save_list("val", val)
            test_list = save_list("test", test)
            for variant in VARIANTS:
                save_yaml(variant, {"train": save_list(f"train_{variant}", train + parts[variant]),
                                    "val": val_list, "test": test_list})
            for sigma in (10, 20):
                noisy = []
                for index, path in enumerate(test, 1):
                    noisy_path = Path(f"noise_{sigma}/images") / (path.stem + ".png")
                    label_path = Path(f"noise_{sigma}/labels") / (path.stem + ".txt")
                    (stage / noisy_path).parent.mkdir(parents=True, exist_ok=True)
                    (stage / label_path).parent.mkdir(parents=True, exist_ok=True)
                    with Image.open(stage / path) as image:
                        pixels = np.asarray(image.convert("RGB"), dtype=np.float32)
                    seed = int.from_bytes(hashlib.sha256(f"{SEED}:{path.stem}".encode()).digest()[:8], "big")
                    noise = np.random.default_rng(seed).standard_normal(pixels.shape, dtype=np.float32)
                    result = np.clip(np.rint(pixels + sigma * noise), 0, 255).astype(np.uint8)
                    Image.fromarray(result).save(stage / noisy_path, compress_level=0)
                    shutil.copyfile(stage / "labels" / (path.stem + ".txt"), stage / label_path)
                    noisy.append(noisy_path)
                    if index % 150 == 0:
                        print(f"Фолд {fold}, шум {sigma}: {index}/{len(test)}", flush=True)
                save_yaml(f"noise_{sigma}", {"train": val_list, "val": val_list,
                                             "test": save_list(f"noise_{sigma}", noisy)})
            print(f"Фолд {fold}: 2160 train / 240 val / 600 test", flush=True)
        write_json(stage / "manifest.json", {"seed": SEED, "dataset_sha256": fingerprint.hexdigest(),
                                            "counts": {k: len(v) for k, v in records.items()}, "repaired_jpeg": repairs})
        stage.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--data", type=Path, default=DATA_DIR, help="Папка для подготовленных данных")
    args = parser.parse_args()
    prepare(args.root.resolve(), args.data.resolve())
