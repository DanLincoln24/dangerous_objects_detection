"""Plan, download and review fixed Poly Haven 1K Diffuse maps."""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from _background_io import (
    base_row, command_line, contact_sheets, download_image, file_hash, json_url,
    paths, read_csv, write_csv, write_json,
)


IDS = (
    "wood_table_001", "wood_table", "wood_table_large", "wood_table_worn",
    "fine_grained_wood", "kitchen_wood", "lacquered_cherry_wood", "dark_wood",
    "american_walnut_veneer", "angli_veneer", "ash_veneer", "bamboo_veneer",
    "black_oak_veneer", "black_walnut_veneer_01", "black_walnut_veneer_02",
    "black_walnut_veneer_03", "cherry_veneer", "european_walnut_veneer_04",
    "european_walnut_veneer_05", "grey_oak_veneer_01", "grey_oak_veneer_02",
    "mocha_oak_veneer", "natural_walnut_veneer", "oak_veneer_01", "oak_veneer_02",
    "oak_veneer_03", "oak_veneer_04", "oak_veneer_05", "okoume_veneer",
    "olive_veneer", "plywood", "red_oak_veneer", "rosewood_veneer1",
    "rosewood_veneer_02", "sapele_veneer", "silver_oak_veneer_01",
    "silver_oak_veneer_02", "teak_veneer", "walnut_veneer", "walnut_veneer_02",
    "washed_grey_oak_veneer", "white_maple_veneer", "white_oak_veneer",
)


def plan_one(asset_id):
    source_url = f"https://polyhaven.com/a/{asset_id}"
    row = base_row(
        "polyhaven", asset_id, "surface_diffuse_1k", title=asset_id,
        source_url=source_url, license="CC0 1.0", license_url="https://polyhaven.com/license",
        width=1024, height=1024,
    )
    try:
        image = json_url(f"https://api.polyhaven.com/files/{asset_id}")["Diffuse"]["1k"]["jpg"]
        row.update(download_url=image["url"], bytes=image["size"], md5=image["md5"])
    except (OSError, ValueError, KeyError) as error:
        row.update(status="plan_error", reason=str(error))
    return row


def plan(args, manifest, current):
    ids = list(dict.fromkeys(args.id or IDS))[:min(args.limit or 50, 50)]
    previous = {row["source_id"]: row for row in current if row.get("download_url")}
    missing = [asset_id for asset_id in ids if asset_id not in previous]
    with ThreadPoolExecutor(max_workers=4) as executor:
        previous.update(zip(missing, executor.map(plan_one, missing)))
    rows = [previous[asset_id] for asset_id in ids]
    write_json(manifest, rows)
    return rows


def download_one(project, root, row):
    if not row.get("download_url"):
        return row
    target = root / "diffuse_1k" / f"{row['source_id']}.jpg"
    try:
        download_image(row["download_url"], target, md5=row["md5"], size=row["bytes"])
        row.update(
            image_path=target.relative_to(project).as_posix(), sha256=file_hash(target),
            status="downloaded_pending_review", reason="",
        )
    except (OSError, ValueError) as error:
        row.update(status="download_error", reason=str(error))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command_line(parser)
    parser.add_argument("--profile", default="surfaces", choices=("surfaces",))
    parser.add_argument("--id", action="append", help="Limit planning to an explicit Poly Haven asset ID")
    parser.add_argument("--review-file", type=Path)
    args = parser.parse_args()
    if args.id and any(not re.fullmatch(r"[a-z0-9_]+", asset_id) for asset_id in args.id):
        parser.error("--id accepts a Poly Haven asset ID with lowercase letters, digits and underscores")
    project, root, manifest = paths(args, "polyhaven")
    current = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else []
    registry = root / "registry.csv"
    combined = {row["source_id"]: row for row in read_csv(registry)}
    if args.mode == "plan":
        rows = plan(args, manifest, current)
    else:
        if not manifest.is_file():
            parser.error("run plan for this batch before downloading")
        with ThreadPoolExecutor(max_workers=4) as executor:
            rows = list(executor.map(lambda row: download_one(project, root, row), current))
        contact_sheets(
            root / "review", [
                (row["source_id"], project / row["image_path"], row["title"])
                for row in rows if row.get("image_path")
            ], args.batch,
        )
    for row in rows:
        existing = combined.get(row["source_id"], {})
        if args.mode == "plan" and existing.get("image_path"):
            continue
        if row.get("sha256") and row["sha256"] == existing.get("sha256") and existing.get("status") in {"accepted", "rejected", "duplicate"}:
            row.update(status=existing["status"], reason=existing["reason"])
        combined[row["source_id"]] = row
    decisions = read_csv(args.review_file) if args.review_file else []
    for decision in decisions:
        row = combined[decision["source_id"]]
        if row.get("image_path") and decision["status"] in {"accepted", "duplicate", "rejected"}:
            row.update(status=decision["status"], reason=decision.get("reason", ""))
    first_by_hash = {}
    for row in combined.values():
        if row["status"] == "accepted":
            matches = first_by_hash.get(row["sha256"])
            if matches:
                row.update(status="duplicate", reason=f"Same SHA-256 as {matches}")
            else:
                first_by_hash[row["sha256"]] = row["source_id"]
    write_csv(registry, combined.values())
    print(f"Poly Haven {args.batch}: {sum(bool(r.get('download_url')) for r in rows)} scheduled, "
          f"{sum(bool(r.get('image_path')) for r in combined.values())} downloaded, "
          f"{sum(r['status'] == 'accepted' for r in combined.values())} reviewed reserve maps")


if __name__ == "__main__":
    main()
