"""Plan, download, and prepare visual review for Open Images train masks."""

import argparse
import csv
import hashlib
import io
import os
import re
import struct
import subprocess
import tempfile
import threading
import time
import zipfile
import zlib
from collections import Counter, defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image, ImageDraw, ImageOps


GOOGLE = "https://storage.googleapis.com/openimages/"
PHOTO = "https://open-images-dataset.s3.amazonaws.com/train/{image_id}.jpg"
PHOTO_HTTP = "http://s3.amazonaws.com/open-images-dataset/train/{image_id}.jpg"
MASK = GOOGLE + "v5/train-masks/train-masks-{shard}.zip"
METADATA_URL = GOOGLE + "2018_04/train/train-images-boxable-with-rotation.csv"
CLASS_LISTS = {
    "segmentation_classes.txt": GOOGLE + "v7/oidv7-classes-segmentation.txt",
    "class_descriptions.csv": GOOGLE + "v7/oidv7-class-descriptions-boxable.csv",
}
ANNOTATION_LICENSE = "https://creativecommons.org/licenses/by/4.0/"
PUBLISHED_IMAGE_LICENSE = "CC BY 2.0 (Open Images dataset attribution)"
PROFILES = {
    "one_time": {
        name: ("one_time", 250) for name in (
            "Stapler", "Pen", "Ruler", "Eraser", "Calculator",
            "Computer mouse", "Flashlight", "Remote control",
        )
    },
    "targets": {
        "Handgun": ("handgun", 200),
        "Knife": ("knife", 100),
        "Kitchen knife": ("knife", 100),
    },
}
SHARDS = "0123456789abcdef"
FIELDS = (
    "source", "source_id", "image_id", "instance_id", "class", "pool",
    "source_url", "license", "image_path", "mask_path", "sha256", "status",
    "label_id", "mask_url", "mask_member", "mask_license", "author",
    "original_url", "original_cdn_url", "image_http_url", "landing_url", "author_url", "rotation", "download_url",
    "mask_sha256", "object_sha256", "object_dhash", "reason",
    "image_width", "image_height", "mask_width", "mask_height",
)
NAME = re.compile(r"([0-9a-f]{16})_(m[0-9a-z_]+)_([a-f0-9]{8})\.png")
BATCH_NAME = re.compile(r"[A-Za-z0-9_-]+")
EOCD = struct.Struct("<4s4H2LH")
CENTRAL_HEADER = struct.Struct("<4s6H3I5H2I")
FLICKR_LOCK = threading.Lock()
FLICKR_STOP = threading.Event()
FLICKR_NEXT = 0.0


class RateLimited(OSError):
    """The source requested that further requests wait."""


def wait_for_flickr():
    global FLICKR_NEXT
    with FLICKR_LOCK:
        if FLICKR_STOP.is_set():
            raise RateLimited("Flickr returned HTTP 429 earlier in this run")
        wait_seconds = FLICKR_NEXT - time.monotonic()
        if wait_seconds > 0 and FLICKR_STOP.wait(wait_seconds):
            raise RateLimited("Flickr returned HTTP 429 earlier in this run")
        FLICKR_NEXT = time.monotonic() + 0.8


def request_bytes(url, *, byte_range=None, expected_size=None):
    command = [
        "curl", "--silent", "--show-error", "--fail", "--location",
        "--connect-timeout", "18", "--max-time", "120",
        "--header", "Accept-Encoding: identity",
        "--user-agent", "SourceAssets/OpenImages-train/1.0",
        "--write-out", "\n%{http_code}\t%header{content-range}\t%header{retry-after}",
    ]
    if byte_range is not None:
        command.extend(("--range", byte_range))
    flickr = (urlsplit(url).hostname or "").endswith(".staticflickr.com")
    for attempt in range(3):
        if flickr:
            wait_for_flickr()
        result = subprocess.run([*command, "--", url], capture_output=True,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        data, _, footer = result.stdout.rpartition(b"\n")
        status, _, headers = footer.decode(errors="replace").partition("\t")
        content_range, _, retry_after = headers.partition("\t")
        if status == "429":
            if flickr:
                FLICKR_STOP.set()
            suffix = f" with Retry-After {retry_after}" if retry_after else ""
            raise RateLimited(f"{url} returned HTTP 429{suffix}")
        if result.returncode:
            detail = result.stderr.decode(errors="replace").strip()
            error = f"{url}: {detail or f'curl exited with code {result.returncode}'}"
        elif byte_range is not None and (status != "206" or not content_range.startswith("bytes ")):
            error = f"{url} did not honor range {byte_range}"
        elif expected_size is not None and len(data) != expected_size:
            error = f"Wrong response size for {url} {byte_range}: {len(data)} instead of {expected_size}"
        else:
            return data, content_range
        if attempt == 2 or status in {"400", "403", "404", "410", "416"}:
            raise OSError(error)
        time.sleep(2 ** attempt)


def atomic_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        temporary.write_bytes(data)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_csv(path, rows, fields=FIELDS):
    target = io.StringIO(newline="")
    writer = csv.DictWriter(target, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    atomic_bytes(path, target.getvalue().encode("utf-8"))


def csv_rows(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def class_ids(cache):
    for name, url in CLASS_LISTS.items():
        path = cache / name
        if not path.is_file():
            contents, _ = request_bytes(url)
            atomic_bytes(path, contents)
    segmented = set((cache / "segmentation_classes.txt").read_text().splitlines())
    with (cache / "class_descriptions.csv").open(encoding="utf-8", newline="") as file:
        return {name: mid for mid, name in csv.reader(file) if mid in segmented}


def central_contents(url, pool, storage):
    # These official archives use classic end records and can have more members
    # than the record's 16-bit count. Parse until the declared byte size.
    tail_path = storage / "tail.bin"
    if tail_path.is_file():
        tail = tail_path.read_bytes()
    else:
        tail, _ = request_bytes(url, byte_range="-65557")
        atomic_bytes(tail_path, tail)
    offset = tail.rfind(b"PK\x05\x06")
    if offset < 0:
        raise zipfile.BadZipFile(f"Missing ZIP directory in {url}")
    _, disk, directory_disk, _, _, length, start, comment_size = EOCD.unpack_from(tail, offset)
    if disk or directory_disk or offset + EOCD.size + comment_size != len(tail):
        raise zipfile.BadZipFile(f"Unexpected ZIP end record in {url}")
    step = 4 * 1024 * 1024
    ranges = [(first, min(first + step, start + length))
              for first in range(start, start + length, step)]

    def fetch(bounds):
        first, end = bounds
        path = storage / f"{first}_{end}.bin"
        if path.is_file() and path.stat().st_size == end - first:
            return path.read_bytes()
        content, _ = request_bytes(url, byte_range=f"{first}-{end - 1}", expected_size=end - first)
        atomic_bytes(path, content)
        return content

    return b"".join(pool.map(fetch, ranges))


def directory_entries(contents):
    position = 0
    while position < len(contents):
        header = CENTRAL_HEADER.unpack_from(contents, position)
        if header[0] != b"PK\x01\x02":
            raise zipfile.BadZipFile("Invalid mask archive central directory signature")
        filename_length, extra_length, comment_length = header[10:13]
        filename_start = position + CENTRAL_HEADER.size
        filename = contents[filename_start:filename_start + filename_length].decode("utf-8")
        # ZIP local-header offset, compressed size, CRC, and compression method.
        yield filename, header[16], header[8], header[7], header[4]
        position = filename_start + filename_length + extra_length + comment_length
    if position != len(contents):
        raise zipfile.BadZipFile("Invalid mask archive central directory length")


def shard_index(cache, shard, wanted_ids, pool):
    cached = cache / "mask_index" / f"{shard}.csv"
    if cached.is_file():
        return csv_rows(cached)

    local_archive = cache / f"train-masks-{shard}.zip"
    if local_archive.is_file():
        with zipfile.ZipFile(local_archive) as archive:
            entries = [
                (item.filename, item.header_offset, item.compress_size, item.CRC, item.compress_type)
                for item in archive.infolist()
            ]
    else:
        preloaded = cache / f"mask_zip_central_{shard}.bin"
        contents = (preloaded.read_bytes() if preloaded.is_file() else
                    central_contents(MASK.format(shard=shard), pool, cache / "archive_index" / shard))
        entries = directory_entries(contents)
    rows = []
    for member, offset, size, crc, compression in entries:
        match = NAME.fullmatch(member.rsplit("/", 1)[-1])
        if not match:
            continue
        image_id, filename_mid, instance_id = match.groups()
        mid = "/" + filename_mid.replace("m", "m/", 1)
        if mid in wanted_ids:
            rows.append(dict(image_id=image_id, label_id=mid, instance_id=instance_id,
                             member=member, offset=offset, size=size, crc=crc,
                             compression=compression))
    fields = ("image_id", "label_id", "instance_id", "member", "offset", "size", "crc", "compression")
    write_csv(cached, rows, fields)
    print(f"Indexed shard {shard}: {len(rows):,} masks in the requested labels", flush=True)
    return rows


def photo_metadata(cache, requested):
    # The full official metadata may be fetched once, asynchronously. A partial
    # file still supplies attribution for its completely downloaded records.
    complete = cache / "image_metadata.csv"
    partial = cache / "image_metadata.csv.part"
    found = {}
    if complete.is_file() or partial.is_file():
        with (complete if complete.is_file() else partial).open(
                encoding="utf-8", errors="replace", newline="") as file:
            found.update({
                row["ImageID"]: row for row in csv.DictReader(file)
                if row.get("ImageID") in requested and row.get("Rotation") is not None
            })
    if complete.is_file():
        return found

    fields = ("ImageID", "Subset", "OriginalURL", "OriginalLandingURL", "License",
              "AuthorProfileURL", "Author", "Title", "OriginalSize", "OriginalMD5",
              "Thumbnail300KURL", "Rotation")
    for chunk in sorted((cache / "image_metadata_parts").glob("*.csv")):
        body = chunk.read_bytes()
        if not chunk.name.startswith("0000000000_"):
            body = body.split(b"\n", 1)[-1]
        body = body.rsplit(b"\n", 1)[0]
        for row in csv.DictReader(io.StringIO(body.decode("utf-8", errors="replace")), fieldnames=fields):
            if (row.get("ImageID") in requested and row.get("Subset") == "train" and
                    row.get("Rotation") is not None):
                found[row["ImageID"]] = row
    return found


def fetch_photo_metadata(cache, workers):
    complete = cache / "image_metadata.csv"
    if complete.is_file():
        return
    _, size_header = request_bytes(METADATA_URL, byte_range="0-0", expected_size=1)
    length = int(size_header.rsplit("/", 1)[1])
    step = 8 * 1024 * 1024
    ranges = [(first, min(first + step, length)) for first in range(0, length, step)]
    parts = cache / "image_metadata_parts"

    def fetch(bounds):
        first, end = bounds
        path = parts / f"{first:010d}_{end:010d}.csv"
        if not path.is_file() or path.stat().st_size != end - first:
            content, _ = request_bytes(METADATA_URL, byte_range=f"{first}-{end - 1}", expected_size=end - first)
            atomic_bytes(path, content)
        return path

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch, bounds) for bounds in ranges}
        for number, future in enumerate(as_completed(futures), 1):
            future.result()
            if number % 8 == 0:
                print(f"Metadata: {number}/{len(ranges)} completed ranges", flush=True)
    temporary = cache / "image_metadata.assembling"
    with temporary.open("wb") as file:
        for first, end in ranges:
            file.write((parts / f"{first:010d}_{end:010d}.csv").read_bytes())
    os.replace(temporary, complete)


def base_directory(project, pool):
    return project / "data" / "source_assets" / pool / "openimages"


def current_flickr_url(url):
    parsed = urlsplit(url)
    if not parsed.hostname or not parsed.hostname.endswith(".staticflickr.com"):
        return ""
    elements = parsed.path.strip("/").split("/")
    if len(elements) not in {2, 3} or not elements[-2].isdecimal() or not elements[-1]:
        return ""
    canonical = f"https://live.staticflickr.com/{elements[-2]}/{elements[-1]}"
    return canonical if canonical != url else ""


def metadata_fields(metadata):
    original = metadata.get("OriginalURL") or ""
    return {
        "license": metadata.get("License") or PUBLISHED_IMAGE_LICENSE,
        "original_url": original,
        "original_cdn_url": current_flickr_url(original),
        "landing_url": metadata.get("OriginalLandingURL") or "",
        "author": metadata.get("Author") or "",
        "author_url": metadata.get("AuthorProfileURL") or "",
        "rotation": metadata.get("Rotation") or "",
    }


def plan(project, cache, args):
    names = class_ids(cache)
    all_names = set().union(*PROFILES.values())
    absent = sorted(all_names - names.keys())
    if absent:
        print(f"Requested labels with no official segmentation label: {', '.join(absent)}", flush=True)
    wanted_ids = {names[name] for name in all_names if name in names}
    profiles = PROFILES[args.profile]
    limits = {name: args.limit_per_class if args.limit_per_class is not None else default
              for name, (_, default) in profiles.items()}
    for custom in args.class_limit:
        name, separator, count = custom.partition("=")
        if name not in limits or separator != "=" or not count.isdecimal():
            raise ValueError(f"Expected --class-limit 'CLASS=COUNT' from {tuple(limits)}")
        limits[name] = int(count)
    if set(args.include_class) - profiles.keys():
        raise ValueError(f"Choose --include-class from {tuple(profiles)}")
    selected_names = args.include_class or tuple(profiles)
    index = defaultdict(list)
    with ThreadPoolExecutor(max_workers=args.workers) as requests_pool, \
            ThreadPoolExecutor(max_workers=min(6, len(args.shards))) as shards_pool:
        futures = {shards_pool.submit(shard_index, cache, shard, wanted_ids, requests_pool): shard
                   for shard in args.shards}
        for future in as_completed(futures):
            for entry in future.result():
                index[entry["label_id"]].append(entry)

    selected = defaultdict(list)
    counts = []
    known_metadata = (
        photo_metadata(cache, {entry["image_id"] for entries in index.values() for entry in entries})
        if args.known_originals_only else {}
    )
    for name in selected_names:
        entries_by_image = defaultdict(list)
        for entry in index[names.get(name, "")]:
            entries_by_image[entry["image_id"]].append(entry)
        order = sorted(entries_by_image, key=lambda identifier:
                       hashlib.sha256(f"{args.seed}/{name}/{identifier}".encode()).digest())
        eligible = ([identifier for identifier in order if known_metadata.get(identifier, {}).get("OriginalURL")]
                    if args.known_originals_only else order)
        chosen = eligible[args.offset_per_class:args.offset_per_class + limits[name]]
        counts.append({
            "class": name, "image_candidates": len(order),
            "mask_records": sum(map(len, entries_by_image.values())),
            "eligible_images": len(eligible),
            "planned_images": len(chosen),
            "planned_masks": sum(len(entries_by_image[identifier]) for identifier in chosen),
            "shards": args.shards,
        })
        pool, _ = profiles[name]
        for image_id in chosen:
            for entry in sorted(entries_by_image[image_id], key=lambda record: record["member"]):
                selected[pool].append((name, entry))
    all_images = {entry["image_id"] for entries in selected.values() for _, entry in entries}
    metadata = known_metadata or photo_metadata(cache, all_images)
    for pool in sorted({record[0] for record in profiles.values()}):
        destination = base_directory(project, pool)
        rows = []
        for name, entry in selected[pool]:
            image_id = entry["image_id"]
            mask_name = entry["member"].rsplit("/", 1)[-1]
            rows.append({
                "source": "openimages", "source_id": mask_name, "image_id": image_id,
                "instance_id": entry["instance_id"], "class": name, "pool": pool,
                "source_url": PHOTO.format(image_id=image_id),
                "image_http_url": PHOTO_HTTP.format(image_id=image_id),
                "image_path": (destination / "images" / (image_id + ".jpg")).relative_to(project).as_posix(),
                "mask_path": (destination / "masks" / mask_name).relative_to(project).as_posix(),
                "label_id": entry["label_id"], "mask_url": MASK.format(shard=image_id[0]),
                "mask_member": entry["member"], "mask_license": ANNOTATION_LICENSE,
                "status": "planned", **metadata_fields(metadata.get(image_id, {})),
            })
        write_csv(destination / "plans" / f"{args.batch}.csv", rows)
        pool_counts = [row for row in counts if profiles[row["class"]][0] == pool]
        fields = ("class", "image_candidates", "mask_records", "eligible_images",
                  "planned_images", "planned_masks", "shards")
        write_csv(destination / "plans" / f"{args.batch}_counts.csv", pool_counts, fields)
        print(f"{pool}: {len(rows):,} planned mask records", flush=True)


def remote_mask(cache, row, entry):
    local_archive = cache / f"train-masks-{row['image_id'][0]}.zip"
    if local_archive.is_file():
        with zipfile.ZipFile(local_archive) as archive:
            return archive.read(row["mask_member"])
    offset = int(entry["offset"])
    size = int(entry["size"])
    # The local header precedes the compressed PNG. A small allowance covers
    # the filename and local extra fields with one request per common member.
    last = offset + size + 511
    payload, _ = request_bytes(row["mask_url"], byte_range=f"{offset}-{last}")
    if payload[:4] != b"PK\x03\x04":
        raise zipfile.BadZipFile(f"Invalid local ZIP header: {row['mask_member']}")
    filename_length, extra_length = struct.unpack_from("<HH", payload, 26)
    start = 30 + filename_length + extra_length
    name = payload[30:30 + filename_length].decode("utf-8")
    if name != row["mask_member"]:
        raise zipfile.BadZipFile(f"Unexpected mask archive member: {name}")
    if len(payload) < start + size:
        payload, _ = request_bytes(row["mask_url"], byte_range=f"{offset}-{offset + start + size - 1}",
                                   expected_size=start + size)
    encoded = payload[start:start + size]
    compression = int(entry["compression"])
    if compression == zipfile.ZIP_STORED:
        decoded = encoded
    elif compression == zipfile.ZIP_DEFLATED:
        decoded = zlib.decompress(encoded, -15)
    else:
        raise zipfile.BadZipFile(f"Unsupported mask compression method {compression}")
    if zlib.crc32(decoded) != int(entry["crc"]):
        raise zipfile.BadZipFile(f"Mask checksum mismatch: {row['mask_member']}")
    return decoded


def verify_image_format(data, image_format):
    with Image.open(io.BytesIO(data), formats=[image_format]) as image:
        image.verify()
    with Image.open(io.BytesIO(data), formats=[image_format]) as image:
        image.load()


def ensure_image(path, image_format, fetch):
    if path.is_file():
        content = path.read_bytes()
        try:
            verify_image_format(content, image_format)
            return content
        except (OSError, SyntaxError):
            pass
    content = fetch()
    verify_image_format(content, image_format)
    atomic_bytes(path, content)
    return content


def cutout(photo, segmentation, rotation=0):
    mask = segmentation.convert("L").point(lambda value: 255 if value else 0)
    if mask.getextrema() != (0, 255):
        raise ValueError("Mask lacks foreground or background")
    oriented = ImageOps.exif_transpose(photo)
    mask_ratio = mask.width / mask.height
    orientations = (photo.rotate(rotation, expand=True), oriented, photo) if rotation else (oriented, photo)
    reference = min(orientations, key=lambda image: abs(image.width / image.height - mask_ratio))
    if abs(reference.width / reference.height / mask_ratio - 1) > 0.03:
        raise ValueError(f"Photo and mask aspect ratios differ: {reference.size} versus {mask.size}")
    alpha = mask.resize(reference.size, Image.Resampling.NEAREST)
    bounds = alpha.getbbox()
    rgba = reference.convert("RGBA")
    rgba.putalpha(alpha)
    cropped = rgba.crop(bounds)
    clean = Image.new("RGBA", cropped.size)
    clean.alpha_composite(cropped)
    return clean, reference


def image_fingerprints(crop):
    exact = hashlib.sha256(struct.pack("<II", *crop.size) + crop.tobytes()).hexdigest()
    grayscale = Image.new("RGB", crop.size, "#a9a9a9")
    grayscale.paste(crop, mask=crop.getchannel("A"))
    small = grayscale.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    dhash = 0
    for y in range(8):
        for x in range(8):
            dhash = dhash * 2 + (small.getpixel((x, y)) > small.getpixel((x + 1, y)))
    return exact, f"{dhash:016x}"


def photo_rotation(row):
    try:
        return int(float(row.get("rotation", "")))
    except (ValueError, OverflowError):
        return 0


def download_photo_group(project, cache, photo_rows, entries, args):
    path = project / photo_rows[0]["image_path"]
    lead = photo_rows[0]
    original = lead.get("original_url", "")
    original_cdn = lead.get("original_cdn_url", "")
    download_url = lead["source_url"]
    if args.flickr_originals:
        download_url = original
    elif args.s3_http:
        download_url = lead["image_http_url"]
    if path.is_file() and lead.get("download_url"):
        download_url = lead["download_url"]

    def fetch_photo():
        nonlocal download_url
        if args.masks_only:
            raise OSError("Photo request deferred in masks-only mode")
        try:
            return request_bytes(download_url)[0]
        except RateLimited:
            raise
        except OSError:
            if not args.flickr_originals or not original_cdn or download_url == original_cdn:
                raise
            download_url = original_cdn
            return request_bytes(download_url)[0]

    try:
        if args.masks_only and not path.is_file():
            raise OSError("Photo request deferred in masks-only mode")
        if not download_url and not path.is_file():
            raise OSError("Original photo URL is missing from the downloaded image metadata")
        photo_content = ensure_image(path, "JPEG", fetch_photo)
        photo = Image.open(io.BytesIO(photo_content))
        photo.load()
        photo_hash = hashlib.sha256(photo_content).hexdigest()
        photo_error = ""
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        photo = None
        photo_hash = ""
        photo_error = f"Photo: {error}"
    results = []
    for item in photo_rows:
        row = dict(item)
        row["sha256"] = photo_hash
        row["download_url"] = download_url if photo_hash else ""
        row["reason"] = photo_error
        try:
            content = ensure_image(project / row["mask_path"], "PNG",
                                   lambda: remote_mask(cache, row, entries[row["mask_member"]]))
            with Image.open(io.BytesIO(content)) as mask:
                row["mask_sha256"] = hashlib.sha256(content).hexdigest()
                row["mask_width"], row["mask_height"] = mask.size
                if photo is not None:
                    rotation = photo_rotation(row) if download_url in {original, original_cdn} else 0
                    crop, reference = cutout(photo, mask, rotation)
                    row["image_width"], row["image_height"] = reference.size
                    row["object_sha256"], row["object_dhash"] = image_fingerprints(crop)
                    row["status"] = "review_pending"
                else:
                    row["status"] = "mask_downloaded" if args.masks_only else "download_error"
        except (OSError, ValueError, SyntaxError, zipfile.BadZipFile, zlib.error,
                Image.DecompressionBombError) as error:
            row["status"] = "download_error"
            row["reason"] = ". ".join(part for part in (photo_error, f"Mask: {error}") if part)
        results.append(row)
    if photo is not None:
        photo.close()
    return results


def download(project, cache, args):
    found = False
    for pool in sorted({profile[0] for profile in PROFILES[args.profile].values()}):
        destination = base_directory(project, pool)
        plan_file = destination / "plans" / f"{args.batch}.csv"
        if not plan_file.is_file():
            raise FileNotFoundError(f"Run plan first: {plan_file}")
        planned = csv_rows(plan_file)
        found = found or bool(planned)
        previous = {row["source_id"]: row for row in csv_rows(destination / "registry.csv")}
        metadata = photo_metadata(cache, {row["image_id"] for row in [*previous.values(), *planned]})
        work = defaultdict(list)
        for row in [*previous.values(), *planned]:
            row["image_http_url"] = PHOTO_HTTP.format(image_id=row["image_id"])
            item_metadata = metadata.get(row["image_id"])
            if item_metadata:
                row.update(metadata_fields(item_metadata))
        write_csv(plan_file, planned)
        previous_photo_urls = {
            row["image_path"]: row["download_url"] for row in previous.values() if row.get("download_url")
        }
        for row in planned:
            row["download_url"] = previous_photo_urls.get(row["image_path"], "")
            work[row["image_path"]].append(row)
            previous.setdefault(row["source_id"], row)
        entries = {}
        for shard in {row["image_id"][0] for row in planned}:
            entries.update({row["member"]: row for row in csv_rows(cache / "mask_index" / f"{shard}.csv")})
        write_csv(destination / "registry.csv", previous.values())
        process_groups(project, cache, args, pool, work, entries, previous, destination / "registry.csv")
        apply_exact_object_duplicates(previous.values())
        write_csv(destination / "registry.csv", previous.values())
        for name in sorted({row["class"] for row in previous.values()}):
            group = [row for row in previous.values() if row["class"] == name]
            statuses = Counter(row["status"] for row in group)
            photos = {row["image_id"] for row in group if row.get("sha256")}
            masks = sum(bool(row.get("mask_sha256")) for row in group)
            print(f"{pool}/{name}: {len(group):,} records, {len(photos):,} photos, {masks:,} masks, {dict(statuses)}",
                  flush=True)
    if not found:
        print("No candidates in this batch", flush=True)


def process_groups(project, cache, args, pool, work, entries, previous, output):
    cap = args.max_completed_per_pool
    already_complete = {
        row["source_id"] for row in previous.values() if row.get("object_sha256") and
        (project / row["image_path"]).is_file() and (project / row["mask_path"]).is_file()
    } if cap is not None else set()
    complete_hashes = {previous[identifier]["object_sha256"] for identifier in already_complete}
    remaining = ([row for row in group if row["source_id"] not in already_complete]
                 for group in work.values())
    pending = iter(group for group in remaining if group)
    if cap is not None and args.flickr_originals:
        pending = iter(sorted(pending, key=lambda group: not bool(group[0]["original_url"])))

    finished = 0
    deferred = deque()
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        in_flight = {}
        while True:
            while len(in_flight) < args.workers:
                available = cap - len(complete_hashes) - sum(in_flight.values()) if cap is not None else None
                if available is not None and available <= 0:
                    break
                group = deferred.popleft() if deferred else next(pending, None)
                if group is None:
                    break
                if available is not None and available < len(group):
                    deferred.appendleft(group[available:])
                    group = group[:available]
                future = workers.submit(download_photo_group, project, cache, group, entries, args)
                in_flight[future] = len(group)
            if not in_flight:
                break
            done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in done:
                in_flight.pop(future)
                for row in future.result():
                    old = previous[row["source_id"]]
                    if (row["status"] == "review_pending" and old.get("status") in
                            {"accepted", "rejected", "duplicate", "near_duplicate"}
                            and row["object_sha256"] == old.get("object_sha256")):
                        row["status"] = old["status"]
                        row["reason"] = old["reason"]
                    previous[row["source_id"]] = row
                    if row.get("object_sha256"):
                        complete_hashes.add(row["object_sha256"])
                finished += 1
                if finished % 50 == 0:
                    write_csv(output, previous.values())
                    print(f"{pool}: processed {finished:,}/{len(work):,} photos", flush=True)
    if cap is not None:
        print(f"{pool}: {len(complete_hashes):,}/{cap:,} verified distinct image-and-mask pairs", flush=True)


def apply_exact_object_duplicates(rows):
    eligible = [row for row in rows if row.get("object_sha256") and
                row["status"] in {"accepted", "review_pending"}]
    keepers = {}
    for row in sorted(eligible, key=lambda record: (record["status"] != "accepted", record["source_id"])):
        keeper = keepers.setdefault(row["object_sha256"], row["source_id"])
        if keeper != row["source_id"]:
            row["status"] = "duplicate"
            row["reason"] = f"Exact object hash matches {keeper}"


def apply_review(project, args):
    if args.decisions is None or not args.decisions.is_file():
        raise ValueError("Provide --decisions with source_id,status,reason CSV columns")
    decisions = {row["source_id"]: row for row in csv_rows(args.decisions)}
    for item in decisions.values():
        if item["status"] not in {"accepted", "rejected", "duplicate", "near_duplicate"}:
            raise ValueError(f"Unknown visual review status: {item['status']}")
    files = {}
    for pool in sorted({record[0] for record in PROFILES[args.profile].values()}):
        destination = base_directory(project, pool) / "registry.csv"
        files[destination] = csv_rows(destination)
    indexed = {row["source_id"]: row for rows in files.values() for row in rows}
    for source_id, decision in decisions.items():
        if source_id not in indexed or not indexed[source_id].get("object_sha256"):
            raise ValueError(f"Visual decision requires a verified image and mask: {source_id}")
        indexed[source_id]["status"] = decision["status"]
        indexed[source_id]["reason"] = decision["reason"]
    for path, rows in files.items():
        apply_exact_object_duplicates(rows)
        if path.is_file():
            write_csv(path, rows)


def contact_sheets(project, args):
    for pool in sorted({record[0] for record in PROFILES[args.profile].values()}):
        destination = base_directory(project, pool)
        registry = {row["source_id"]: row for row in csv_rows(destination / "registry.csv")}
        planned = csv_rows(destination / "plans" / f"{args.batch}.csv")
        classes = defaultdict(list)
        for item in planned:
            row = registry.get(item["source_id"], {})
            if row.get("object_sha256"):
                classes[row["class"]].append(row)
        sheets = destination / "review" / args.batch
        index = []
        for name, group in classes.items():
            for start in range(0, len(group), 40):
                part = group[start:start + 40]
                sheet = Image.new("RGB", (1500, ((len(part) + 4) // 5) * 158), "#f6f2ec")
                draw = ImageDraw.Draw(sheet)
                filename = f"{name.lower().replace(' ', '_')}_{start // 40 + 1:03d}.jpg"
                for tile, row in enumerate(part):
                    left, top = (tile % 5) * 300, (tile // 5) * 158
                    with Image.open(project / row["image_path"]) as photo, Image.open(project / row["mask_path"]) as mask:
                        urls = {row.get("original_url"), row.get("original_cdn_url")}
                        rotation = photo_rotation(row) if row.get("download_url") in urls else 0
                        crop, source = cutout(photo, mask, rotation)
                        source = ImageOps.contain(source.convert("RGB"), (140, 123))
                        crop.thumbnail((142, 123), Image.Resampling.LANCZOS)
                        sheet.paste(source, (left + 5, top + 5))
                        sheet.paste(crop, (left + 152, top + 5), crop)
                    code = f"{start + tile + 1:04d}  {row['image_id']}  {row['instance_id']}"
                    draw.text((left + 7, top + 135), code, fill="#212121")
                    index.append(dict(sheet=filename, tile=start + tile + 1, source_id=row["source_id"]))
                sheets.mkdir(parents=True, exist_ok=True)
                sheet.save(sheets / filename, quality=87)
        write_csv(sheets / "index.csv", index, ("sheet", "tile", "source_id"))
        print(f"{pool}: {len(index):,} visual review cards", flush=True)


def update_metadata(project, cache, args):
    for pool in sorted({record[0] for record in PROFILES[args.profile].values()}):
        registry = base_directory(project, pool) / "registry.csv"
        if not registry.is_file():
            continue
        rows = csv_rows(registry)
        metadata = photo_metadata(cache, {row["image_id"] for row in rows})
        for row in rows:
            if row["image_id"] in metadata:
                row.update(metadata_fields(metadata[row["image_id"]]))
        write_csv(registry, rows)
        print(f"{pool}: attribution metadata for {len(metadata):,} distinct photo IDs", flush=True)


def reconcile_masks(project, args):
    for pool in sorted({record[0] for record in PROFILES[args.profile].values()}):
        registry = base_directory(project, pool) / "registry.csv"
        rows = csv_rows(registry)
        recovered = 0
        for row in rows:
            path = project / row["mask_path"]
            if row.get("mask_sha256") or not path.is_file():
                continue
            data = path.read_bytes()
            try:
                verify_image_format(data, "PNG")
            except (OSError, SyntaxError, Image.DecompressionBombError):
                continue
            row["mask_sha256"] = hashlib.sha256(data).hexdigest()
            with Image.open(io.BytesIO(data)) as mask:
                row["mask_width"], row["mask_height"] = mask.size
            if not row["sha256"]:
                row["status"] = "mask_downloaded"
                row["reason"] = "Verified local mask after an interrupted download"
            recovered += 1
        if recovered:
            write_csv(registry, rows)
        print(f"{pool}: {recovered:,} previously unregistered local masks verified", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "download", "review", "mark", "metadata", "reconcile"))
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--profile", choices=tuple(PROFILES), required=True)
    parser.add_argument("--batch", default="first")
    parser.add_argument("--limit-per-class", type=int)
    parser.add_argument("--class-limit", action="append", default=[], metavar="CLASS=COUNT")
    parser.add_argument("--include-class", action="append", default=[])
    parser.add_argument("--offset-per-class", type=int, default=0)
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--shards", default=SHARDS, help="Restrict the training shard prefixes, e.g. 01 for a pilot.")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max-completed-per-pool", type=int,
                        help="Stop once this many distinct decoded photo-and-mask pairs are on disk.")
    parser.add_argument("--decisions", type=Path)
    parser.add_argument("--flickr-originals", action="store_true",
                        help="Fetch the original URL from official image metadata in place of S3.")
    parser.add_argument("--s3-http", action="store_true", help="Use the public HTTP S3 endpoint for photos.")
    parser.add_argument("--masks-only", action="store_true", help="Fetch masks without requesting any missing photos.")
    parser.add_argument("--known-originals-only", action="store_true",
                        help="Restrict a plan to photo IDs with a known original URL.")
    parser.add_argument("--fetch-metadata", action="store_true", help="Fetch official metadata in metadata mode.")
    args = parser.parse_args()
    if (not BATCH_NAME.fullmatch(args.batch) or not args.shards or
            set(args.shards) - set(SHARDS) or len(set(args.shards)) != len(args.shards)):
        parser.error("Use a simple batch name and unique hexadecimal shard characters")
    if (args.workers < 1 or args.offset_per_class < 0 or
            (args.limit_per_class is not None and args.limit_per_class < 0) or
            (args.max_completed_per_pool is not None and args.max_completed_per_pool < 1)):
        parser.error("Use a positive worker count and nonnegative limits/offset")
    if args.flickr_originals and args.s3_http:
        parser.error("Choose either Flickr originals or the HTTP S3 source")
    project = args.project.resolve()
    cache = project / "data" / "source_assets" / "_cache" / "openimages"
    try:
        if args.mode == "plan":
            plan(project, cache, args)
        elif args.mode == "download":
            download(project, cache, args)
        elif args.mode == "metadata":
            if args.fetch_metadata:
                fetch_photo_metadata(cache, args.workers)
            update_metadata(project, cache, args)
        elif args.mode == "mark":
            apply_review(project, args)
        elif args.mode == "reconcile":
            reconcile_masks(project, args)
        else:
            contact_sheets(project, args)
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
