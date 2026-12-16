"""Consolidate source plans, verified assets, and visual-review decisions."""

import argparse
import csv
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


CORE = (
    "source", "source_id", "image_id", "instance_id", "class", "pool", "source_url",
    "license", "image_path", "mask_path", "sha256", "status",
)
TARGETS = dict(one_time=9400, reusable=1600, handgun=100, knife=100, backgrounds=200)
EXCLUDE = {"duplicate", "duplicate_exact", "rejected", "invalid", "download_failed", "download_error", "mask_error"}
ALIASES = {"mouse": "computer mouse", "kitchen knife": "knife", "cellphone": "cell phone"}


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def save_csv(path, rows, fields):
    scratch = path.with_suffix(".part")
    with scratch.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)
    for delay in (0.05, 0.1, 0.2, 0.4, None):
        try:
            scratch.replace(path)
            break
        except PermissionError:
            if delay is None:
                raise
            time.sleep(delay)


def plans(path):
    if path.suffix == ".csv":
        return csv_rows(path)
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8-sig") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(data, list):
        return data
    for field in ("rows", "entries", "candidates", "items", "assets", "records"):
        if isinstance(data.get(field), list):
            return data[field]
    raise ValueError(f"Unsupported plan format in {path}")


def row_key(row):
    return tuple(str(row.get(field) or "") for field in ("pool", "source", "source_id", "instance_id"))


def row_id(row):
    return "/".join(row_key(row))


def relative_path(project, value):
    if not value:
        return None
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Path must be relative to the project: {value}")
    return project / relative


def sources(root):
    for pool in TARGETS:
        folder = root / pool
        if folder.is_dir():
            yield from sorted(path for path in folder.iterdir() if path.is_dir() and not path.name.startswith("_"))


def load_sources(root):
    rows = {}
    for directory in sources(root):
        candidates = sorted([*directory.glob("plan*"), *(directory / "plans").glob("*.csv")])
        plan_rows = [row for path in candidates
                     if path.suffix in {".csv", ".jsonl", ".json"} and not path.stem.endswith("_counts")
                     for row in plans(path)]
        registry_path = directory / "registry.csv"
        completed = csv_rows(registry_path) if registry_path.is_file() else []
        for row in plan_rows + completed:
            for name in tuple(row):
                if isinstance(row[name], (dict, list)):
                    del row[name]
            row.setdefault("source", directory.name)
            row.setdefault("pool", directory.parent.name)
            if not row.get("source_id"):
                continue
            row.setdefault("status", "planned")
            rows[row_key(row)] = row
        review = directory / "review.csv"
        if review.is_file():
            by_id = {str(r["source_id"]): r for r in completed}
            for decision in csv_rows(review):
                row = by_id.get(decision["source_id"])
                if row and row.get("sha256") == decision.get("sha256") and decision.get("status"):
                    row.update({name: decision[name] for name in ("status", "reason", "duplicate_of") if decision.get(name)})
    return list(rows.values())


def canonical_class(row):
    label = re.sub(r"\s+", " ", str(row.get("class", "")).lower().replace("_", " ")).strip()
    if row.get("pool") == "backgrounds":
        return "real_scene" if row.get("source") == "commons" else "surface_texture"
    return ALIASES.get(label, label)


def local_cutout(image_path, mask_path, embedded, rotation=0, normalize=True):
    with Image.open(image_path) as image:
        if not (mask_path or embedded):
            return ImageOps.exif_transpose(image).convert("RGB")
        if mask_path:
            with Image.open(mask_path) as raster:
                mask = raster.convert("L")
            ratio = mask.width / mask.height
            options = [ImageOps.exif_transpose(image), image]
            if rotation:
                options.insert(0, image.rotate(rotation, expand=True))
            reference = min(options, key=lambda variant: abs(variant.width / variant.height - ratio))
            if abs(reference.width / reference.height / ratio - 1) > 0.02:
                raise ValueError("photo and mask aspect ratios differ")
            cutout = reference.convert("RGBA")
            if mask.size != cutout.size:
                mask = mask.resize(cutout.size, Image.Resampling.NEAREST)
            cutout.putalpha(mask)
        else:
            cutout = image.convert("RGBA")
    bbox = cutout.getchannel("A").getbbox()
    if not bbox:
        raise ValueError("empty mask")
    cutout = cutout.crop(bbox)
    if not normalize:
        return cutout
    normalized = Image.new("RGBA", cutout.size)
    normalized.alpha_composite(cutout)
    return normalized


def visible_preview(cutout):
    canvas = Image.new("RGB", cutout.size, (211, 217, 222))
    canvas.paste(cutout, mask=cutout.getchannel("A") if cutout.mode == "RGBA" else None)
    return canvas


def d_hash(image):
    resized = image.resize((9, 9), Image.Resampling.LANCZOS)
    pixels = visible_preview(resized).convert("L").tobytes()
    bits = 0
    for y in range(8):
        for x in range(8):
            index = y * 9 + x
            bits = bits << 1 | (pixels[index] > pixels[index + 1])
            bits = bits << 1 | (pixels[index] > pixels[index + 9])
    return bits


def local_files(project, row):
    photo = relative_path(project, row.get("image_path"))
    mask = relative_path(project, row.get("mask_path"))
    preview = relative_path(project, row.get("preview_path"))
    has_photo = bool(photo and photo.is_file() and row.get("sha256"))
    has_mask = bool(mask and mask.is_file())
    has_alpha = str(row.get("alpha_embedded", "")).lower() in {"1", "true", "yes"}
    row.update(photo_verified=int(has_photo), separate_mask_present=int(has_mask), alpha_present=int(has_photo and has_alpha))
    row["preview_verified"] = int(bool(preview and preview.is_file() and row.get("preview_sha256")))
    if has_photo and has_mask and row.get("status") == "mask_error":
        row["acquisition_status"] = "unverified_pair"
    elif has_photo and (has_mask or has_alpha or row.get("pool") == "backgrounds"):
        row["acquisition_status"] = "complete"
    elif has_photo:
        row["acquisition_status"] = "original_without_mask"
    elif has_mask:
        row["acquisition_status"] = "mask_without_original"
    else:
        row["acquisition_status"] = "no_local_asset"
    return photo, mask if has_mask else None


def rotation_for(row):
    try:
        return int(float(row.get("rotation") or 0))
    except ValueError:
        return 0


def asset_facts(project, row):
    photo, mask = local_files(project, row)
    if not row["photo_verified"] or row.get("status") in EXCLUDE:
        return None
    if row.get("pool") != "backgrounds" and not (mask or row["alpha_present"]):
        return None
    try:
        image = local_cutout(photo, mask, row["alpha_present"], rotation_for(row))
        fingerprint = hashlib.sha256(f"{image.width}x{image.height}:".encode())
        fingerprint.update(image.tobytes())
        return fingerprint.hexdigest(), d_hash(image)
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        row["coordinator_note"] = str(error)
        return None


def compare(project, rows):
    visual_pairs = []
    exact = {}
    buckets = defaultdict(list)
    ordered = sorted(rows, key=lambda row: (row.get("status") != "accepted", row_key(row)))
    for row in ordered:
        facts = asset_facts(project, row)
        if facts is None:
            if row.get("status") == "accepted":
                row.update(status="needs_review", coordinator_note="required verified original or readable mask missing")
            continue
        fingerprint, visual = facts
        row["verified_pixel_sha256"] = fingerprint
        group = canonical_class(row)
        if row.get("pool") == "backgrounds":
            mark = (group, str(row["sha256"]))
        else:
            mark = ("object", fingerprint)
        if mark in exact:
            row.update(status="duplicate_exact", duplicate_of=row_id(exact[mark]))
            continue
        exact[mark] = row
        matches = {}
        for shift in range(0, 128, 16):
            key = (group, shift, visual >> shift & 0xFFFF)
            for other_visual, other_row in buckets[key]:
                distance = (visual ^ other_visual).bit_count()
                if distance <= 7:
                    matches[row_id(other_row)] = (distance, other_row)
            buckets[key].append((visual, row))
        for distance, other in sorted(matches.values(), key=lambda pair: pair[0])[:3]:
            visual_pairs.append(dict(row_a=row_id(other), row_b=row_id(row), distance=distance, review_status="pending"))
            if row.get("source") != "polyhaven" and row.get("status") == other.get("status") == "accepted":
                row.update(status="needs_duplicate_review", coordinator_note="near match with another accepted source record")
    return visual_pairs


def stats(rows):
    verified_assets = set()
    for row in rows:
        if row.get("acquisition_status") != "complete":
            continue
        if row.get("pool") == "backgrounds":
            verified_assets.add(row["sha256"])
        elif row.get("separate_mask_present") or row.get("alpha_present"):
            verified_assets.add(row.get("verified_pixel_sha256") or row.get("object_sha256")
                                or (row["sha256"], row.get("mask_sha256") or row_id(row)))
    return dict(
        records_found=len(rows),
        photos_downloaded=len({str(r.get("image_path")) for r in rows if r.get("photo_verified")}),
        previews_downloaded=len({str(r.get("preview_path")) for r in rows if r.get("preview_verified")}),
        masks_downloaded=len({str(r.get("mask_path")) for r in rows if r.get("separate_mask_present")}),
        alpha_originals=len({str(r.get("image_path")) for r in rows if r.get("alpha_present")}),
        complete_assets=len(verified_assets),
        accepted_unique=sum(r.get("status") == "accepted" for r in rows),
        duplicates=sum(str(r.get("status")).startswith("duplicate") for r in rows),
    )


def summarize(rows):
    summaries = []
    for pool, target in TARGETS.items():
        pooled = [r for r in rows if r.get("pool") == pool and r.get("source") not in {"polyhaven", "stanford"}]
        facts = stats(pooled)
        summaries.append(dict(pool=pool, source="all", **{"class": "all"}, **facts,
                              target=target, deficit=max(0, target - facts["complete_assets"])))
    groups = defaultdict(list)
    for row in rows:
        for label in ("all", str(row.get("class") or "unknown")):
            groups[(row["pool"], row["source"], label)].append(row)
    for (pool, source, label), entries in sorted(groups.items()):
        summaries.append(dict(pool=pool, source=source, **{"class": label}, **stats(entries)))
    return summaries


def sheets(project, root, source_filter, rows):
    grouped = defaultdict(list)
    for row in rows:
        if f"{row['pool']}/{row['source']}" != source_filter or not row.get("photo_verified"):
            continue
        grouped[str(row.get("class", "unknown"))].append(row)
    destination = root / source_filter / "review_sheets"
    destination.mkdir(parents=True, exist_ok=True)
    for label, entries in grouped.items():
        for start in range(0, len(entries), 30):
            batch = entries[start:start + 30]
            width, height, columns = 190, 143, 5
            canvas = Image.new("RGB", (columns * width, ((len(batch) + columns - 1) // columns) * height), "white")
            pen = ImageDraw.Draw(canvas)
            for index, row in enumerate(batch):
                x, y = index % columns * width, index // columns * height
                image_path = relative_path(project, row["image_path"])
                mask_path = relative_path(project, row.get("mask_path")) if row.get("separate_mask_present") else None
                try:
                    image = local_cutout(image_path, mask_path, row.get("alpha_present"), rotation_for(row), normalize=False)
                    image.thumbnail((width - 10, height - 19), Image.Resampling.LANCZOS)
                    image = visible_preview(image)
                    canvas.paste(image, (x + (width - image.width) // 2, y + 15))
                except (OSError, ValueError):
                    pass
                pen.text((x + 5, y + 1), str(row.get("source_id", ""))[:30], fill="black")
            slug = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
            canvas.save(destination / f"{slug}_{start // 30 + 1:02d}.jpg", quality=89)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--sheets", action="append", default=[], metavar="POOL/SOURCE")
    parser.add_argument("--sheets-only", action="store_true", help="make sheets without refreshing the consolidated CSV files")
    parser.add_argument("--download-only", action="store_true", help="summarize the loaders' file checks without generating a visual-review queue")
    args = parser.parse_args()
    project = args.project.resolve()
    root = project / "data" / "source_assets"
    rows = load_sources(root)
    if args.sheets_only:
        selected = set(args.sheets)
        for row in rows:
            if f"{row['pool']}/{row['source']}" in selected:
                local_files(project, row)
    else:
        if args.download_only:
            for row in rows:
                local_files(project, row)
        else:
            pairs = compare(project, rows)
            save_csv(root / "duplicate_review.csv", pairs, ("row_a", "row_b", "distance", "review_status"))
        extras = sorted(set().union(*(row.keys() for row in rows)) - set(CORE))
        save_csv(root / "registry.csv", sorted(rows, key=row_key), (*CORE, *extras))
        summary = summarize(rows)
        summary_fields = ("pool", "source", "class", *stats([]), "target", "deficit")
        save_csv(root / "summary.csv", summary, summary_fields)
        print(Counter(row.get("status") for row in rows))
        for entry in summary[:len(TARGETS)]:
            print(entry)
    for source_filter in args.sheets:
        if source_filter not in {f"{directory.parent.name}/{directory.name}" for directory in sources(root)}:
            parser.error(f"Unknown pool/source: {source_filter}")
        sheets(project, root, source_filter, rows)


if __name__ == "__main__":
    main()
