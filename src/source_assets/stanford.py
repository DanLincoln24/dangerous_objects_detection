"""Download the stapler photo/mask reserve from the Stanford Office Object Database."""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urljoin

from PIL import Image

from _background_io import REGISTRY_FIELDS, download_image, fetch, file_hash, write_json
from registry import csv_rows, save_csv


INDEX = "https://ai.stanford.edu/~asaxena/robotdatacollection/synthetic/staplers/"
FIELDS = (*REGISTRY_FIELDS, "mask_url", "mask_sha256")


def plan(project, directory, limit):
    cache = project / "data/source_assets/_cache/stanford_staplers.html"
    html = cache.read_text(encoding="utf-8") if cache.is_file() else fetch(INDEX).decode("utf-8")
    images = set(re.findall(r'href="staplers\.(\d{3})\.jpg"', html))
    masks = set(re.findall(r'href="mask\.(\d{3})\.jpg"', html))
    ids = sorted(images & masks)[:limit]
    if not ids:
        raise ValueError("No paired Stanford stapler files in directory index")
    rows = []
    for ident in ids:
        photo = f"staplers.{ident}.jpg"
        mask = f"mask.{ident}.jpg"
        rows.append(dict(
            source="stanford", source_id=ident, image_id=ident, instance_id=ident,
            pool="one_time", source_url=urljoin(INDEX, photo), download_url=urljoin(INDEX, photo),
            mask_url=urljoin(INDEX, mask), license="Redistribution terms unconfirmed",
            image_path=(directory / "images" / photo).relative_to(project).as_posix(),
            mask_path=(directory / "masks" / mask).relative_to(project).as_posix(),
            status="planned", **{"class": "Stapler"},
        ))
    write_json(directory / "plan.json", rows)
    print(f"Stanford staplers: {len(rows)} planned photo/mask pairs", flush=True)


def download_one(project, row):
    result = dict(row)
    for path_field, url_field, hash_field in (("image_path", "download_url", "sha256"), ("mask_path", "mask_url", "mask_sha256")):
        local = project / row[path_field]
        try:
            download_image(row[url_field], local)
            result[hash_field] = file_hash(local)
        except (OSError, ValueError) as error:
            result["reason"] = str(error)
    if result.get("sha256") and result.get("mask_sha256"):
        with Image.open(project / result["image_path"]) as photo, Image.open(project / result["mask_path"]) as mask:
            low, high = mask.convert("L").getextrema()
            if photo.size == mask.size and low < high:
                result["status"] = "reserve_pair"
                return result
        result["reason"] = "mask dimensions or content failed validation"
        result["status"] = "mask_error"
        return result
    result["status"] = "download_error"
    return result


def download(project, directory):
    plan_path = directory / "plan.json"
    if not plan_path.is_file():
        raise ValueError("Run plan first")
    entries = json.loads(plan_path.read_text(encoding="utf-8"))
    registry = directory / "registry.csv"
    rows = {r["source_id"]: r for r in csv_rows(registry)} if registry.is_file() else {}
    with ThreadPoolExecutor(max_workers=5) as executor:
        for result in executor.map(lambda row: download_one(project, row), entries):
            rows[result["source_id"]] = result
            save_csv(registry, rows.values(), FIELDS)
    print(f"Stanford reserve: {sum(row['status'] == 'reserve_pair' for row in rows.values())} validated pairs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "download"))
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--profile", default="reserve", choices=("reserve",))
    parser.add_argument("--limit-per-class", type=int, default=200)
    args = parser.parse_args()
    if not 1 <= args.limit_per_class <= 200:
        parser.error("Require between 1 and 200 candidates")
    project = args.project.resolve()
    directory = project / "data/source_assets/one_time/stanford"
    directory.mkdir(parents=True, exist_ok=True)
    try:
        if args.mode == "plan":
            plan(project, directory, args.limit_per_class)
        else:
            download(project, directory)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Stanford: {error}\n")


if __name__ == "__main__":
    main()
