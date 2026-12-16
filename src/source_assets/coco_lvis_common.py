"""Shared selective planning and download support for COCO and LVIS."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import csv
import hashlib
import heapq
from http.client import HTTPException
from itertools import zip_longest
import json
from pathlib import Path
import re
import shutil
import tempfile
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from zipfile import ZipFile, is_zipfile


COCO_ORIGINAL = "http://images.cocodataset.org/"
COCO_S3 = "https://s3.amazonaws.com/images.cocodataset.org/"
FIELDS = (
    "source", "source_id", "image_id", "instance_id", "class", "pool",
    "source_url", "download_url", "license", "license_url", "attribution_url", "annotation_license",
    "image_path", "mask_path", "polygon_path", "image_width", "image_height", "sha256", "mask_sha256",
    "object_sha256", "visual_hash", "bbox", "status", "reason",
)
COLLECTED = {"downloaded", "needs_review", "accepted", "rejected"}


@dataclass(frozen=True)
class Dataset:
    name: str
    classes: tuple
    annotation_url: str
    annotation_member: str
    annotation_license: str


def atomic_write(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        write(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def download_file(url, destination, validate, timeout=30, attempts=3):
    if destination.exists() and validate(destination):
        return
    for attempt in range(attempts):
        try:
            def receive(path):
                request = Request(url, headers={"User-Agent": "SourceAssetCollection/1.0"})
                with urlopen(request, timeout=timeout) as response, path.open("wb") as target:
                    shutil.copyfileobj(response, target)
                if not validate(path):
                    raise ValueError(f"Invalid file returned by {url}")

            atomic_write(destination, receive)
            return
        except (OSError, ValueError, HTTPException) as error:
            if attempt == attempts - 1 or (isinstance(error, HTTPError) and error.code in (403, 404)):
                raise
            time.sleep(2 ** attempt)


class AnnotationFile:
    def __init__(self, path, member):
        self.path = path
        self.member = member
        self.document = None

    def array(self, key):
        if self.document is not None:
            yield from self.document.get(key, [])
            return

        def parse(handle):
            try:
                import ijson
            except ImportError:
                if self.path.stat().st_size >= 100_000_000:
                    raise RuntimeError("Install ijson to stream the large annotation archive.")
                self.document = json.load(handle)
                yield from self.document.get(key, [])
            else:
                yield from ijson.items(handle, f"{key}.item", use_float=True, buf_size=4 * 1024 * 1024)

        if self.path.suffix == ".zip":
            with ZipFile(self.path) as archive, archive.open(self.member) as handle:
                yield from parse(handle)
        else:
            with self.path.open("rb") as handle:
                yield from parse(handle)


def row_key(row):
    return row["source_id"]


def sha256_file(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def open_annotations(args, dataset, assets):
    member = dataset.annotation_member.format(split=args.split)
    if args.annotations:
        return AnnotationFile(args.annotations, member)
    url = dataset.annotation_url.format(split=args.split)
    path = assets / "_cache" / "coco_lvis" / url.rsplit("/", 1)[1]
    download_file(url, path, is_zipfile, timeout=120)
    return AnnotationFile(path, member)


def photo_details(image):
    coco_url = image.get("coco_url", "")
    match = re.search(r"/((?:train|val)2017)/([0-9]{12}\.jpg)$", coco_url)
    if match is None:
        raise ValueError(f"Missing COCO2017 path for image {image['id']}")
    return "/".join(match.groups())


def create_plan(args, dataset, assets, plan_file):
    document = open_annotations(args, dataset, assets)
    categories = {entry["id"]: entry["name"] for entry in document.array("categories")}
    classes = args.classes or dataset.classes
    missing = sorted(set(classes) - set(categories.values()))
    if missing:
        print(f"Classes missing in annotations: {', '.join(missing)}", flush=True)

    fields = ("id", "width", "height", "coco_url", "license", "flickr_url")
    images = {
        entry["id"]: {field: entry[field] for field in fields if field in entry}
        for entry in document.array("images")
    }
    licenses = {}
    if dataset.name == "coco":
        licenses.update({entry["id"]: entry for entry in document.array("licenses")})
    image_licenses = {}
    if dataset.name == "lvis":
        coco_cache = assets / "_cache" / "coco_lvis" / "annotations_trainval2017.zip"
        for path in args.coco_annotations or [coco_cache]:
            if not path.exists():
                continue
            members = [""] if path.suffix != ".zip" else [
                f"annotations/instances_{split}2017.json" for split in ("train", "val")
            ]
            for member in members:
                coco = AnnotationFile(path, member)
                licenses.update({entry["id"]: entry for entry in coco.array("licenses")})
                for entry in coco.array("images"):
                    image_licenses[entry["id"]] = {
                        field: entry[field] for field in ("license", "flickr_url") if field in entry
                    }

    category_ids = {key for key, name in categories.items() if name in classes}
    heaps = defaultdict(list)
    cap = args.limit_per_class + args.offset
    for ann in document.array("annotations"):
        if ann["category_id"] not in category_ids or ann.get("iscrowd"):
            continue
        segments = ann.get("segmentation")
        if not isinstance(segments, list) or not any(len(poly) >= 6 for poly in segments):
            continue
        x, y, width, height = ann["bbox"]
        image = images[ann["image_id"]]
        if min(width, height) < 14 or ann["area"] < 250:
            continue
        clipped = x < 2 or y < 2 or x + width > image["width"] - 2 or y + height > image["height"] - 2
        fill = min(ann["area"] / (width * height), 1.0)
        margin = min(width, height)
        # Clear, adequately sampled silhouettes first. Mix image IDs inside each quality tier.
        tie = int.from_bytes(hashlib.blake2b(str(ann["id"]).encode(), digest_size=8).digest(), "big")
        rank = (not clipped, min(int(margin // 20), 8), min(int(fill * 5), 4), tie, ann["id"])
        heap = heaps[ann["category_id"]]
        if len(heap) < cap:
            heapq.heappush(heap, (rank, ann))
        elif rank > heap[0][0]:
            heapq.heapreplace(heap, (rank, ann))

    by_class = []
    for class_name in classes:
        category_id = next((key for key, name in categories.items() if name == class_name), None)
        selected = sorted(heaps[category_id], reverse=True)[args.offset:cap]
        class_rows = []
        for _, ann in selected:
            image = images[ann["image_id"]]
            photo = image_licenses.get(image["id"], image)
            license_row = licenses.get(photo.get("license"), {})
            path = photo_details(image)
            attribution_url = photo.get("flickr_url", "")
            photo_urls = [COCO_ORIGINAL + path, COCO_S3 + path]
            if attribution_url.startswith(("http://", "https://")):
                photo_urls.insert(1, attribution_url.replace("http://", "https://", 1))
            source_id = str(ann["id"])
            if dataset.name == "lvis" and args.split == "val":
                source_id = f"val_{source_id}"
            class_rows.append({
                "source": dataset.name, "source_id": source_id,
                "image_id": str(image["id"]), "instance_id": str(ann["id"]),
                "class": class_name, "pool": "reusable", "source_url": COCO_ORIGINAL + path,
                "license": license_row.get("name", "Unverified COCO photograph license"),
                "license_url": license_row.get("url", ""),
                "attribution_url": attribution_url,
                "annotation_license": dataset.annotation_license,
                "annotation_url": dataset.annotation_url.format(split=args.split),
                "photo": path, "photo_urls": photo_urls, "width": image["width"], "height": image["height"],
                "bbox": ann["bbox"], "segmentation": ann["segmentation"],
            })
        by_class.append(class_rows)

    output = [row for group in zip_longest(*by_class) for row in group if row is not None]
    if args.max_records is not None:
        output = output[:args.max_records]
    count_by_class = defaultdict(int)
    for row in output:
        count_by_class[row["class"]] += 1
    for class_name in classes:
        print(f"{dataset.name} {class_name}: {count_by_class[class_name]} planned", flush=True)

    def write(path):
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for entry in output:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    atomic_write(plan_file, write)


def read_registry(path):
    if not path.exists():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return {row_key(row): row for row in csv.DictReader(handle)}


def write_registry(path, rows):
    def write(temporary):
        with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows.values())

    atomic_write(path, write)


def valid_image(path, size, mode):
    from PIL import Image

    try:
        with Image.open(path) as image:
            if image.size != size or (mode and image.mode != mode):
                return False
            image.load()
            return True
    except (OSError, ValueError):
        return False


def valid_flickr_photo(path, expected):
    from PIL import Image

    try:
        with Image.open(path) as image:
            if image.format != "JPEG" or min(image.size) < 160:
                return False
            width, height = image.size
            expected_width, expected_height = expected
            # COCO sometimes resizes the same Flickr photograph. Allow one pixel of rounding.
            if abs(width / expected_width - height / expected_height) * min(expected) > 1.25:
                return False
            image.load()
            return True
    except (OSError, ValueError):
        return False


def object_data(image, mask):
    from PIL import Image

    bbox = mask.getbbox()
    if bbox is None:
        raise ValueError("Empty instance mask")
    crop = image.crop(bbox).convert("RGB")
    alpha = mask.crop(bbox)
    rgba = Image.new("RGBA", crop.size)
    rgba.paste(crop, mask=alpha)
    rgba.putalpha(alpha)
    digest = hashlib.sha256(f"{rgba.width}x{rgba.height}:".encode() + rgba.tobytes()).hexdigest()
    preview = Image.new("RGB", crop.size, "white")
    preview.paste(crop, mask=alpha)
    values = list(preview.convert("L").resize((9, 8), Image.Resampling.LANCZOS).getdata())
    bits = "".join(str(int(values[i] > values[i + 1])) for i in range(71) if i % 9 != 8)
    return digest, f"{int(bits, 2):016x}"


def download_photo(item, destination, size):
    metadata = destination.with_suffix(".url")
    actual_url = metadata.read_text(encoding="utf-8").strip() if metadata.exists() else ""

    def valid(path, url):
        if "staticflickr.com/" in url:
            return valid_flickr_photo(path, size)
        return valid_image(path, size, None)

    if valid(destination, actual_url):
        return actual_url
    errors = []
    for url in item.get("photo_urls", [item["source_url"]]):
        try:
            download_file(url, destination, lambda path: valid(path, url), timeout=12, attempts=1)
            atomic_write(metadata, lambda path: path.write_text(url, encoding="utf-8"))
            return url
        except (OSError, ValueError, HTTPException) as error:
            errors.append(f"{url} ({error})")
    raise OSError(" | ".join(errors))


def save_group(project, assets, directory, candidates, prior):
    from PIL import Image, ImageDraw

    item = candidates[0]
    annotation_size = (item["width"], item["height"])
    photo_path = assets / "reusable" / "_coco_photos" / item["photo"]
    try:
        download_url = download_photo(item, photo_path, annotation_size)
        photo_hash = sha256_file(photo_path)
    except (OSError, ValueError) as error:
        return [dict(row, status="download_error", reason=str(error)) for row in candidates]

    result = []
    with Image.open(photo_path) as source:
        image = source.convert("RGB")
        size = image.size
        scale_x = image.width / annotation_size[0]
        scale_y = image.height / annotation_size[1]
        for item in candidates:
            key = row_key(item)
            mask_path = directory / "masks" / f"{key}.png"
            polygon_path = directory / "polygons" / f"{key}.json"
            previous = prior.get(key, {})
            row = dict(item, image_path=photo_path.relative_to(project).as_posix(),
                       sha256=photo_hash, download_url=download_url,
                       image_width=image.width, image_height=image.height)
            try:
                mask = Image.new("L", size)
                draw = ImageDraw.Draw(mask)
                for polygon in item["segmentation"]:
                    if len(polygon) >= 6 and len(polygon) % 2 == 0:
                        draw.polygon([(x * scale_x, y * scale_y)
                                      for x, y in zip(polygon[::2], polygon[1::2])], fill=255)
                digest, visual_hash = object_data(image, mask)
                polygon = {
                    key: item[key] for key in ("source", "source_id", "image_id", "instance_id",
                                              "annotation_url", "annotation_license", "width",
                                              "height", "bbox", "segmentation")
                }
                polygon.update(image_width=image.width, image_height=image.height)
                if not polygon_path.exists():
                    atomic_write(polygon_path, lambda path: path.write_text(
                        json.dumps(polygon, ensure_ascii=False), encoding="utf-8"))
                if not valid_image(mask_path, size, "L"):
                    atomic_write(mask_path, lambda path: mask.save(path, format="PNG"))
                row.update(mask_path=mask_path.relative_to(project).as_posix(),
                           polygon_path=polygon_path.relative_to(project).as_posix(),
                           mask_sha256=sha256_file(mask_path), object_sha256=digest,
                           visual_hash=visual_hash, bbox=json.dumps(item["bbox"]),
                           status="downloaded", reason="")
                if previous.get("status") in {"accepted", "rejected", "duplicate"}:
                    if previous.get("sha256") == photo_hash and previous.get("object_sha256") == digest:
                        row.update(status=previous["status"], reason=previous["reason"])
            except (OSError, ValueError) as error:
                row.update(status="mask_error", reason=str(error))
            result.append(row)
    return result


def overlap(project, row, other):
    from PIL import Image, ImageChops

    if not row.get("mask_path") or not other.get("mask_path"):
        return 0
    with Image.open(project / row["mask_path"]) as mask, Image.open(project / other["mask_path"]) as previous:
        if mask.size != previous.size:
            return 0
        union = ImageChops.lighter(mask, previous).histogram()[255]
        return ImageChops.darker(mask, previous).histogram()[255] / union if union else 0


def download_plan(args, dataset, project, assets, directory, plan_file):
    registry_path = directory / "registry.csv"
    prior = read_registry(registry_path)
    sibling = "lvis" if dataset.name == "coco" else "coco"
    existing = read_registry(assets / "reusable" / sibling / "registry.csv")
    opposite_images = defaultdict(list)
    digests = {}
    for row in [*existing.values(), *prior.values()]:
        if row.get("object_sha256") and row["status"] in COLLECTED:
            digests[row["object_sha256"]] = row
            if row["source"] == sibling:
                opposite_images[row["image_id"]].append(row)

    groups = defaultdict(list)
    with plan_file.open(encoding="utf-8") as handle:
        for line in handle:
            candidate = json.loads(line)
            groups[candidate["image_id"]].append(candidate)
    outcomes = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        pending = executor.map(
            lambda group: save_group(project, assets, directory, group, prior), groups.values()
        )
        for index, rows in enumerate(pending, 1):
            for row in rows:
                key = row_key(row)
                if row["status"] == "downloaded":
                    digest = row["object_sha256"]
                    earlier = digests.get(digest)
                    if earlier and (earlier["source"], earlier["source_id"]) == (dataset.name, key):
                        earlier = None
                    if earlier is None:
                        earlier = next((other for other in opposite_images[row["image_id"]]
                                        if overlap(project, row, other) >= 0.85), None)
                    if earlier:
                        row.update(status="duplicate",
                                   reason=f"Same cutout as {earlier['source']}:{earlier['source_id']}")
                    else:
                        digests[digest] = row
                outcomes[key] = prior[key] = row
            if index % 20 == 0:
                write_registry(registry_path, prior)
                print(f"{dataset.name}: {index}/{len(groups)} photos processed", flush=True)
    write_registry(registry_path, prior)
    photos = {row["image_id"] for row in outcomes.values() if row.get("image_path")}
    masks = sum(bool(row.get("mask_path")) for row in outcomes.values())
    print(f"{dataset.name}: {len(outcomes)} records, {len(photos)} photos, {masks} masks", flush=True)


def run(dataset):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "download"))
    parser.add_argument("--project", default=".", type=Path)
    parser.add_argument("--profile", default="reusable", choices=("reusable",))
    parser.add_argument("--split", default="train", choices=("train", "val"))
    parser.add_argument("--limit-per-class", default=250, type=int)
    parser.add_argument("--max-records", type=int)
    parser.add_argument("--offset", default=0, type=int)
    parser.add_argument("--classes", nargs="+")
    parser.add_argument("--batch", default="initial")
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--coco-annotations", type=Path, action="append")
    parser.add_argument("--workers", default=12, type=int)
    args = parser.parse_args()
    if args.limit_per_class < 1 or args.offset < 0 or args.workers < 1:
        parser.error("Use positive limits and workers, and a nonnegative offset.")
    if args.max_records is not None and args.max_records < 1:
        parser.error("Use a positive total record limit.")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.batch):
        parser.error("Use a batch label containing only letters, digits, hyphens and underscores.")
    project = args.project.resolve()
    assets = project / "data" / "source_assets"
    directory = assets / args.profile / dataset.name
    plan_file = directory / f"plan_{args.batch}.jsonl"
    if args.mode == "plan":
        create_plan(args, dataset, assets, plan_file)
    else:
        download_plan(args, dataset, project, assets, directory, plan_file)
