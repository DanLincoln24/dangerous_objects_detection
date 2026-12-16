"""Plan and resume fallback target photographs with Commons file metadata."""

import argparse
import csv
import re
from html import unescape
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit

from PIL import Image, ImageDraw, ImageOps

from _background_io import REGISTRY_FIELDS, download_image, file_hash, json_url, read_csv
from pngimg import inspect_png


API = "https://commons.wikimedia.org/w/api.php"
CATEGORIES = {
    "handgun": "Category:Firearms on transparent background",
    "knife": "Category:Chef's knives",
}
HANDGUN_TERMS = re.compile(
    r"pistol|handgun|glock|beretta|walther|mauser c96|luger|1911|m1911|sig.sauer|h&k usp|"
    r"desert eagle|tokarev|makarov|browning hi.power|cz.?\d|heckler.*usp|m9a\d|p38",
    re.I,
)
HANDGUN_EXCLUDED = re.compile(
    r"revolver|rifle|machine gun|carbine|shotgun|sniper|submachine|granatpistole|signalpistole|beretta 38", re.I
)
FIELDS = (*REGISTRY_FIELDS, "object_sha256", "alpha_embedded", "upstream_sha1", "upstream_size", "thumbnail_url")


def query(**parameters):
    response = json_url(API + "?" + urlencode({"action": "query", "format": "json", "formatversion": 2, **parameters}))
    if "error" in response:
        raise ValueError(str(response["error"]))
    return response


def clean(metadata, key):
    return unescape(re.sub(r"<[^>]*>", "", metadata.get(key, {}).get("value", ""))).strip()


def write_rows(path, rows):
    pending = path.with_suffix(".part")
    with pending.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)


def plan(root, profile, offset, limit, destination):
    members = []
    continuation = {}
    while True:
        data = query(list="categorymembers", cmtitle=CATEGORIES[profile], cmtype="file", cmlimit="500", **continuation)
        members.extend(data["query"]["categorymembers"])
        continuation = data.get("continue")
        if not continuation:
            break

    candidates = [m for m in members if m["title"].lower().endswith((".png", ".jpg", ".jpeg", ".webp"))]
    if profile == "handgun":
        candidates = [m for m in candidates if not HANDGUN_EXCLUDED.search(m["title"])]
        candidates.sort(key=lambda member: not bool(HANDGUN_TERMS.search(member["title"])))
    else:
        candidates.sort(key=lambda member: not member["title"].lower().endswith((".png", ".webp")))
    rows = {r["source_id"]: r for r in read_csv(destination / "plan.csv")}
    selected = candidates[offset:offset + limit]
    for start in range(0, len(selected), 15):
        batch = selected[start:start + 15]
        data = query(
            prop="imageinfo", pageids="|".join(str(m["pageid"]) for m in batch),
            iiprop="url|size|sha1|mime|extmetadata", iiurlwidth="330",
            iiextmetadatafilter="LicenseShortName|LicenseUrl|Attribution|Artist|Credit|Copyrighted",
        )
        for page in data["query"]["pages"]:
            if not page.get("imageinfo"):
                continue
            info = page["imageinfo"][0]
            metadata = info.get("extmetadata", {})
            suffix = Path(urlsplit(info["url"]).path).suffix.lower()
            asset_id = str(page["pageid"])
            local = destination / "images" / (asset_id + suffix)
            license_name = clean(metadata, "LicenseShortName")
            rows[asset_id] = dict(
                source="commons", source_id=asset_id, image_id=asset_id, instance_id=asset_id,
                pool=profile, source_url=info["descriptionurl"], download_url=info["url"],
                thumbnail_url=info.get("thumburl", ""),
                image_path=local.relative_to(root).as_posix(), license=license_name or "Unspecified",
                license_url=clean(metadata, "LicenseUrl"), author=clean(metadata, "Artist"),
                credit=clean(metadata, "Attribution") or clean(metadata, "Credit"),
                width=info["width"], height=info["height"], title=page["title"],
                source_query=CATEGORIES[profile], upstream_size=info["size"], upstream_sha1=info["sha1"],
                status="planned", **{"class": "Handgun" if profile == "handgun" else "Kitchen knife"},
            )
        write_rows(destination / "plan.csv", rows.values())
    print(f"{profile}: {len(members)} file pages; {len(candidates)} candidates after filename filtering; {len(rows)} planned")


def fetch_target(root, row):
    result = dict(row)
    path = root / row["image_path"]
    try:
        download_image(row["download_url"], path, sha1=row["upstream_sha1"], size=int(row["upstream_size"]))
        result["sha256"] = file_hash(path)
        with Image.open(path) as image:
            image_format = image.format
        if image_format == "PNG":
            try:
                result["object_sha256"] = inspect_png(path)
            except ValueError:
                pass
        if result.get("object_sha256"):
            result.update(status="needs_visual_review", alpha_embedded="1")
        else:
            result.update(status="candidate_without_mask", reason="original has no verified cutout alpha")
    except (OSError, ValueError) as error:
        result.update(status="download_failed", reason=str(error), image_path="")
    return result


def previews(destination, planned):
    rendered = []
    for row in planned:
        thumbnail_url = row.get("thumbnail_url")
        if not thumbnail_url:
            continue
        path = destination / "thumbnails" / (row["source_id"] + Path(urlsplit(thumbnail_url).path).suffix)
        try:
            download_image(thumbnail_url, path)
        except HTTPError as error:
            print(f"{row['source_id']} preview failed: {error}", flush=True)
            if error.code == 429:
                break
            continue
        except (OSError, ValueError) as error:
            print(f"{row['source_id']} preview failed: {error}", flush=True)
            continue
        rendered.append((row["source_id"], path))
    print(f"{len(rendered)} thumbnails available", flush=True)
    for start in range(0, len(rendered), 30):
        batch = rendered[start:start + 30]
        canvas = Image.new("RGB", (900, ((len(batch) + 4) // 5) * 130), "white")
        pen = ImageDraw.Draw(canvas)
        for index, (ident, path) in enumerate(batch):
            with Image.open(path) as image:
                preview = ImageOps.contain(image.convert("RGBA"), (174, 108))
            x, y = index % 5 * 180, index // 5 * 130
            canvas.paste(preview, (x + (180 - preview.width) // 2, y + 15), preview)
            pen.text((x + 4, y), ident, fill="black")
        canvas.save(destination / f"preview_{start // 30 + 1:02d}.jpg", quality=89)


def download(root, destination, planned, selected):
    registry = destination / "registry.csv"
    rows = {r["source_id"]: r for r in read_csv(registry)}
    for row in planned:
        if selected and row["source_id"] not in selected:
            continue
        known = rows.get(row["source_id"], {})
        path = root / row["image_path"]
        if known.get("sha256") and path.is_file() and file_hash(path) == known["sha256"]:
            continue
        result = fetch_target(root, row)
        rows[result["source_id"]] = result
        print(f"{result['source_id']} {result['status']} {result.get('reason', '')}", flush=True)
        write_rows(registry, rows.values())
        if result.get("reason", "").startswith("HTTP Error 429"):
            print("Commons rate limit reached. Resume with selected IDs once the limit clears.", flush=True)
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "preview", "download"))
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--profile", choices=CATEGORIES, required=True)
    parser.add_argument("--limit-per-class", type=int, default=30)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--ids", nargs="+")
    args = parser.parse_args()
    if args.limit_per_class < 1 or args.offset < 0:
        parser.error("Require a positive limit and a nonnegative offset")
    project = args.project.resolve()
    destination = project / "data" / "source_assets" / args.profile / "commons"
    destination.mkdir(parents=True, exist_ok=True)
    try:
        if args.mode == "plan":
            plan(project, args.profile, args.offset, args.limit_per_class, destination)
        else:
            planned = read_csv(destination / "plan.csv")
            if not planned:
                raise ValueError("Run plan first")
            if args.mode == "preview":
                previews(destination, planned)
            else:
                download(project, destination, planned, set(args.ids or []))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Commons targets: {exc}\n")


if __name__ == "__main__":
    main()
