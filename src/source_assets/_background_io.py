"""File and network operations shared by the two background loaders."""

import csv
import hashlib
import json
import os
import socket
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from PIL import Image, ImageDraw, ImageOps


USER_AGENT = "SourceAssetResearch/1.0 (Wikimedia Commons and Poly Haven dataset preparation)"
REGISTRY_FIELDS = (
    "source", "source_id", "image_id", "instance_id", "class", "pool", "source_url",
    "license", "image_path", "mask_path", "sha256", "status", "reason", "title",
    "download_url", "license_url", "author", "credit", "width", "height",
    "thumbnail_path", "source_query",
    "preview_path", "preview_url", "preview_sha256", "original_status",
)


def fetch(url, destination=None):
    for attempt in range(3):
        try:
            request = Request(url, headers={"User-Agent": USER_AGENT})
            with urlopen(request, timeout=30) as response:
                if destination is None:
                    return response.read()
                with destination.open("wb") as stream:
                    while chunk := response.read(1024 * 1024):
                        stream.write(chunk)
            return None
        except HTTPError as error:
            if attempt == 2 or error.code not in {429, 500, 502, 503, 504}:
                raise
            delay = error.headers.get("Retry-After", "")
            if error.code == 429 or (delay.isdigit() and int(delay) > 60):
                raise
            time.sleep(int(delay) if delay.isdigit() else 2 ** (attempt + 1))
        except (URLError, TimeoutError, ConnectionError) as error:
            if attempt == 2 or isinstance(getattr(error, "reason", None), socket.gaierror):
                raise
            time.sleep(2 ** (attempt + 1))


def json_url(url):
    return json.loads(fetch(url))


def file_hash(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def valid_image(path, sha1="", md5="", size=0):
    if not path.is_file() or (size and path.stat().st_size != size):
        return False
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.load()
        source_hash = file_hash(path, "sha1") if sha1 else ""
        return (not sha1 or sha1 == source_hash or int(source_hash, 16) == int(sha1, 36)) and (
            not md5 or file_hash(path, "md5") == md5
        )
    except (OSError, ValueError, Image.DecompressionBombError):
        return False


def download_image(url, target, *, request_delay=0, **checks):
    if valid_image(target, **checks):
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".part")
    try:
        if request_delay:
            time.sleep(request_delay)
        fetch(url, temporary)
        if not valid_image(temporary, **checks):
            raise ValueError("invalid image or upstream checksum/size mismatch")
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def write_csv(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=REGISTRY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def read_csv(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def contact_sheets(directory, images, prefix, per_sheet=40):
    directory.mkdir(exist_ok=True, parents=True)
    for start in range(0, len(images), per_sheet):
        batch = images[start:start + per_sheet]
        columns, width, height = 5, 245, 180
        canvas = Image.new("RGB", (columns * width, ((len(batch) + columns - 1) // columns) * height), "white")
        pen = ImageDraw.Draw(canvas)
        for index, (ident, path, title) in enumerate(batch):
            x, y = index % columns * width, index // columns * height
            with Image.open(path) as image:
                preview = ImageOps.contain(ImageOps.exif_transpose(image).convert("RGB"), (width - 10, height - 31))
            canvas.paste(preview, (x + (width - preview.width) // 2, y + 29))
            pen.text((x + 4, y + 2), str(ident), fill="black")
            label = title[:37].encode("ascii", "replace").decode("ascii")
            pen.text((x + 4, y + 15), label, fill="black")
        canvas.save(directory / f"{prefix}_{start // per_sheet + 1:02d}.jpg", quality=89)


def base_row(source, source_id, class_name, **metadata):
    return dict(
        metadata, source=source, source_id=source_id, image_id=source_id,
        instance_id=source_id, pool="backgrounds", status="planned",
        **{"class": class_name},
    )


def command_line(parser):
    parser.add_argument("mode", choices=("plan", "download"))
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--limit", "--limit-per-class", dest="limit", type=int)
    parser.add_argument("--batch", default="main")


def paths(args, source):
    if not args.batch.replace("_", "").replace("-", "").isalnum() or not args.batch.isascii():
        raise ValueError("use ASCII letters, numbers, underscores, or hyphens for the batch name")
    if args.limit is not None and args.limit < 1:
        raise ValueError("limit must be positive")
    project = args.project.resolve()
    root = project / "data" / "source_assets" / "backgrounds" / source
    root.mkdir(exist_ok=True, parents=True)
    return project, root, root / f"plan_{args.batch}.json"
