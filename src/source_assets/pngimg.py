"""Plan and resume originals from PNGimg category cards."""

import argparse
import csv
import hashlib
import re
import time
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from urllib.request import Request, urlopen

from PIL import Image


BASE = "https://pngimg.com"
LICENSE = "CC BY-NC 4.0"
CATEGORIES = {
    "Stapler": "objects/stapler",
    "Pen": "objects/pen",
    "Key": "objects/key",
    "Calculator": "electronics/calculator",
    "Computer mouse": "electronics/computer_mouse",
    "Ruler": "objects/ruler",
    "Eraser": "objects/eraser",
    "Flashlight": "electronics/flashlight",
}
FIELDS = (
    "source", "source_id", "image_id", "instance_id", "class", "pool", "source_url",
    "license", "image_path", "mask_path", "sha256", "status", "original_url", "license_url",
    "alpha_embedded", "object_sha256", "reason", "title",
)


class Cards(HTMLParser):
    def __init__(self):
        super().__init__()
        self.original = None
        self.cards = {}

    def handle_starttag(self, tag, attributes):
        attrs = dict(attributes)
        if tag == "link" and attrs.get("itemprop") == "contentUrl":
            path = urlsplit(urljoin(BASE, attrs.get("href", "")))
            if path.netloc == "pngimg.com" and re.fullmatch(r"/uploads/[^/]+/[^/]+\.png", path.path, re.I):
                self.original = path.geturl()
        if tag == "a" and attrs.get("itemprop") == "url" and self.original:
            page = urlsplit(urljoin(BASE, attrs.get("href", "")))
            match = re.fullmatch(r"/image/(\d+)", page.path)
            if page.netloc == "pngimg.com" and match:
                self.cards[match.group(1)] = (page.geturl(), self.original, attrs.get("title", ""))
                self.original = None


def open_url(url):
    return urlopen(Request(url, headers={"User-Agent": "SourceAssetsResearch/1.0"}), timeout=20)


def read_csv(path):
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as handle:
            return {row["source_id"]: row for row in csv.DictReader(handle)}
    return {}


def write_csv(path, rows):
    pending = path.with_suffix(".part")
    with pending.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    for delay in (0.05, 0.1, 0.2, 0.4, None):
        try:
            pending.replace(path)
            break
        except PermissionError:
            if delay is None:
                raise
            time.sleep(delay)


def plan(root, profile, classes, offset, limit, destination):
    batch = destination / "plan.csv"
    rows = read_csv(batch)
    cache = root / "data" / "source_assets" / "_cache" / "pngimg"
    cache.mkdir(parents=True, exist_ok=True)
    available = 0
    for label in classes:
        category = CATEGORIES[label]
        listing = cache / f"{category.replace('/', '_')}.html"
        try:
            if listing.is_file():
                content = listing.read_text(encoding="utf-8")
            else:
                with open_url(f"{BASE}/images/{category}") as response:
                    content = response.read().decode("utf-8")
            parser = Cards()
            parser.feed(content)
            if not parser.cards:
                raise ValueError(f"No matching PNGimg cards for {label}")
            if not listing.is_file():
                pending = listing.with_suffix(".part")
                pending.write_text(content, encoding="utf-8")
                pending.replace(listing)
        except (OSError, ValueError) as error:
            print(f"{label}: planning failed: {error}", flush=True)
            continue
        available += 1
        selected = list(parser.cards.items())[offset:offset + limit]
        for asset_id, (page, original, title) in selected:
            local = destination / "images" / f"{asset_id}.png"
            rows[asset_id] = dict(
                source="pngimg", source_id=asset_id, image_id=asset_id, instance_id=asset_id,
                pool=profile, source_url=page, original_url=original, title=title,
                license=LICENSE, license_url=BASE + "/LICENSE", status="planned",
                image_path=local.relative_to(root).as_posix(), **{"class": label},
            )
        print(f"{label}: {len(parser.cards)} cards, {len(selected)} in this batch", flush=True)
        write_csv(batch, rows.values())
    if not available:
        raise RuntimeError("No requested category listings were accessible")


def inspect_png(path):
    with Image.open(path) as image:
        if image.format != "PNG":
            raise ValueError(f"Expected PNG, received {image.format}")
        rgba = image.convert("RGBA")
        alpha = rgba.getchannel("A")
        if alpha.getextrema() != (0, 255):
            raise ValueError("Missing fully transparent or fully opaque pixels")
        box = alpha.getbbox()
        cropped = rgba.crop(box)
        visible = Image.new("RGBA", cropped.size)
        visible.alpha_composite(cropped)
        object_hash = hashlib.sha256(f"{visible.width}x{visible.height}:".encode())
        object_hash.update(visible.tobytes())
        return object_hash.hexdigest()


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def download_one(path, row, replace_existing):
    path.parent.mkdir(parents=True, exist_ok=True)
    result = dict(row)
    temporary = path.with_suffix(".part")
    try:
        if not path.is_file() or replace_existing:
            with open_url(row["original_url"]) as response, temporary.open("wb") as handle:
                while chunk := response.read(256 * 1024):
                    handle.write(chunk)
            temporary.replace(path)
        result["sha256"] = sha256(path)
        result["object_sha256"] = inspect_png(path)
        result.update(status="needs_visual_review", alpha_embedded="1")
    except ValueError as exc:
        result.update(status="rejected", reason=str(exc))
    except OSError as exc:
        if result.get("sha256"):
            result.update(status="rejected", reason=str(exc))
        else:
            result.update(status="download_failed", reason=str(exc), image_path="")
    finally:
        temporary.unlink(missing_ok=True)
    return result


def download(root, destination, classes):
    planned = read_csv(destination / "plan.csv")
    if not planned:
        raise ValueError("Run plan first")
    registry = destination / "registry.csv"
    rows = read_csv(registry)
    pending = []
    for asset_id, row in planned.items():
        if classes and row["class"] not in classes:
            continue
        path = root / row["image_path"]
        previous_hash = rows.get(asset_id, {}).get("sha256")
        if path.is_file() and previous_hash and sha256(path) == previous_hash:
            continue
        pending.append((path, row, bool(previous_hash)))
    with ThreadPoolExecutor(max_workers=4) as executor:
        for result in executor.map(lambda spec: download_one(*spec), pending):
            asset_id = result["source_id"]
            rows[asset_id] = result
            print(f"{asset_id} {result['status']} {result.get('reason', '')}", flush=True)
            write_csv(registry, rows.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "download"))
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--profile", choices=("one_time", "reusable"), default="one_time")
    parser.add_argument("--classes", nargs="+", choices=CATEGORIES)
    parser.add_argument("--limit-per-class", type=int, default=30)
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()
    if not 1 <= args.limit_per_class <= 30 or args.offset < 0:
        parser.error("Require 1–30 candidates per class and a nonnegative offset")
    project = args.project.resolve()
    destination = project / "data" / "source_assets" / args.profile / "pngimg"
    destination.mkdir(parents=True, exist_ok=True)
    try:
        if args.mode == "plan":
            if not args.classes:
                parser.error("plan requires explicit deficit classes via --classes")
            plan(project, args.profile, args.classes, args.offset, args.limit_per_class, destination)
        else:
            download(project, destination, args.classes)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"PNGimg: {exc}\n")


if __name__ == "__main__":
    main()
