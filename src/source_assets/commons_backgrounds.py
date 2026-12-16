"""Discover Wikimedia Commons desk scenes and download reviewed full originals."""

import argparse
import html
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from urllib.error import HTTPError
from urllib.parse import unquote, urlencode, urlsplit, urlunsplit

from _background_io import (
    base_row, command_line, contact_sheets, download_image, file_hash, json_url,
    paths, read_csv, valid_image, write_csv, write_json,
)


API = "https://commons.wikimedia.org/w/api.php"
QUERIES = (
    'intitle:"wooden desk"', 'intitle:"table top" wood', 'intitle:"empty desk"',
    'intitle:"workspace" desk above', 'intitle:"work desk"', 'intitle:"office desk" laptop',
    'intitle:"school desk"', 'intitle:"classroom desk"', 'intitle:"writing desk"',
    'intitle:"student desk"', 'intitle:"desk" "top view"', 'intitle:"desk" "flat lay"',
    'intitle:"desktop" notebook workspace', 'intitle:"tabletop" wood',
    'intitle:"wooden table" notebook', 'intitle:"desk" notebook coffee',
    'intitle:"working at a desk"', 'intitle:"workspace" notebook',
    'intitle:"laptop and coffee"', 'intitle:"desk" laptop "Unsplash"',
    'intitle:"desk" "Pexels"', 'intitle:"desk" "Pixabay"',
    'intitle:"table" notebook "Unsplash"', 'intitle:"flat lay" notebook',
    'intitle:"bureau" ordinateur carnet', 'intitle:"Schreibtisch" Tisch',
    'intitle:"pupitre" école bureau', 'intitle:"escritorio" cuaderno',
    'intitle:"table" "overhead" work', 'intitle:"desk" "overhead"',
    'intitle:"desk" "from above"', 'intitle:"table" "top view" empty',
    'incategory:"School desks"', 'incategory:"Writing desks"',
    'incategory:"Desks"', 'incategory:"Wooden tables"',
    'intitle:"wooden table" surface background', 'intitle:"workstation" desk',
    'intitle:"study table"', 'intitle:"table" laptop notebook workspace',
)
INFO = {
    "action": "query", "prop": "imageinfo", "format": "json", "formatversion": "2",
    "iiprop": "url|size|sha1|mime|extmetadata", "iiurlwidth": 330,
    "iiextmetadatafilter": "Artist|LicenseShortName|LicenseUrl|Credit|ImageDescription",
    "maxlag": 5,
}
UNSUITABLE_TITLE = re.compile(
    r"\b(man|woman|women|person|people|children|child|boy|girl|hands|crowd|"
    r"knife|knives|pistol|handgun|gun|rifle|firearms?|weapon|"
    r"illustration|drawing|engraving|diagram|screenshot|prototype render|evisceration|"
    r"table setting|school class|diffuse|texture map|table has been removed)\b|design for (?:a|an) ",
    re.IGNORECASE,
)
CONTENTS_NEAR_DESK = re.compile(
    r"\b(wood(?:en)?|office|classroom|school|writing|computer|laptop|notebook|workspace|"
    r"workstation|desk|table|desktop|tabletop)\b", re.IGNORECASE
)
PREFERRED_VOLUME = re.compile(
    r"\b(top view|overhead|flat ?lay|from above|table ?top|table surface|"
    r"empty desk|empty table|school desk|work ?table)\b", re.IGNORECASE
)


def api_query(**params):
    data = json_url(API + "?" + urlencode({**INFO, **params}))
    if "error" in data:
        raise ValueError(f"{data['error']['code']}: {data['error']['info']}")
    return data


def clean(value):
    return html.unescape(re.sub(r"<[^>]*>", "", value)).strip()


def media_url(url):
    parts = urlsplit(url)
    if parts.scheme != "https" or parts.netloc not in {"upload.wikimedia.org", "thumb.wikimedia.org"}:
        return ""
    return urlunsplit(parts._replace(query="", fragment=""))


def describe(page, query):
    info = next(iter(page.get("imageinfo", [])), {})
    if not info or info.get("mime") not in {"image/jpeg", "image/png", "image/webp", "image/tiff"}:
        return None
    if min(info.get("width", 0), info.get("height", 0)) < 480:
        return None
    metadata = {key: clean(value.get("value", "")) for key, value in info.get("extmetadata", {}).items()}
    if not metadata.get("LicenseShortName"):
        return None
    original = media_url(info.get("url", ""))
    thumbnail = media_url(info.get("thumburl", ""))
    if not original or not thumbnail:
        return None
    return base_row(
        "commons", str(page["pageid"]), "desk_scene", title=page["title"],
        license=metadata["LicenseShortName"], license_url=metadata.get("LicenseUrl", ""),
        author=metadata.get("Artist", ""), credit=metadata.get("Credit", ""),
        description=metadata.get("ImageDescription", ""),
        source_url=info["descriptionurl"], source_query=query, download_url=original,
        thumbnail_url=thumbnail, width=info["width"], height=info["height"],
        bytes=info["size"], source_sha1=info["sha1"],
    )


def pilot_seeds(project):
    catalog = project / "pilot_integrated_staging" / "catalog.json"
    if not catalog.is_file():
        return []
    records = json.loads(catalog.read_text(encoding="utf-8-sig"))
    ids = []
    for row in records:
        if row.get("role") not in {"empty", "busy"}:
            continue
        url = urlsplit(row.get("source_url", ""))
        match = re.fullmatch(r"commons-(\d+)", row["id"])
        if url.hostname == "commons.wikimedia.org" and (row.get("pageid") or match):
            ids.append(str(row.get("pageid") or match[1]))
    return list(dict.fromkeys(ids))


def search_query(query, continuation):
    try:
        if query.startswith("Category:"):
            params = dict(generator="categorymembers", gcmtitle=query, gcmtype="file", gcmlimit=20)
        else:
            params = dict(generator="search", gsrsearch=query, gsrnamespace=6, gsrwhat="text", gsrlimit=20)
        params.update(continuation)
        data = api_query(**params)
        matches = sorted(data.get("query", {}).get("pages", []), key=lambda page: page.get("index", 0))
        return query, matches, data.get("continue"), None
    except (OSError, ValueError) as error:
        return query, [], None, str(error)


def plan(args, project, manifest, current):
    limit = args.limit or 300
    rows = {row["source_id"]: row for row in current[:limit]}
    earlier = {}
    for earlier_plan in manifest.parent.glob("plan_*.json"):
        if earlier_plan != manifest:
            entries = json.loads(earlier_plan.read_text(encoding="utf-8"))["rows"]
            earlier.update((row["source_id"], row) for row in entries)

    def add_pages(pages, query):
        for page in pages:
            row = describe(page, query)
            if row and len(rows) < limit and row["source_id"] not in earlier:
                rows.setdefault(row["source_id"], row)

    seeds = [
        ident for ident in dict.fromkeys(pilot_seeds(project) + (args.page_id or []))
        if ident not in rows and ident not in earlier
    ]
    errors = {}
    for offset in range(0, len(seeds), 15):
        if len(rows) >= limit:
            break
        part = seeds[offset:offset + 15]
        source = "pilot_catalog_or_explicit_pages"
        try:
            by_id = {
                str(page["pageid"]): page for page in
                api_query(pageids="|".join(part)).get("query", {}).get("pages", [])
                if "pageid" in page
            }
            add_pages((by_id[ident] for ident in part if ident in by_id), source)
        except (OSError, ValueError) as error:
            errors[f"{source} batch {offset // 15 + 1}"] = str(error)

    queries = list(args.query or ()) + [
        "Category:" + category.removeprefix("Category:") for category in (args.category or ())
    ]
    queries = queries or QUERIES
    counts = {}
    continuation_by_query = {}
    if not args.seed_only and len(rows) < limit:
        with ThreadPoolExecutor(max_workers=3) as executor:
            for pages_per_query in range(args.search_pages):
                requested = [
                    query for query in queries if pages_per_query == 0 or continuation_by_query.get(query)
                ]
                search = executor.map(lambda query: search_query(query, continuation_by_query.get(query, {})), requested)
                results = list(search)
                for query, matches, continuation, error in results:
                    if error:
                        errors[query] = error
                    counts[query] = counts.get(query, 0) + len(matches)
                    continuation_by_query[query] = continuation
                # Take results in rank order across queries to diversify the plan.
                for rank in range(max((len(matches) for _, matches, _, _ in results), default=0)):
                    for query, matches, _, _ in results:
                        add_pages(matches[rank:rank + 1], query)
                write_json(manifest, {"rows": list(rows.values()), "search_counts": counts, "errors": errors})
                if len(rows) >= limit or not requested:
                    break
    write_json(manifest, {"rows": list(rows.values()), "search_counts": counts, "errors": errors})
    for query, error in errors.items():
        print(f"Commons plan: {query}: {error}", flush=True)
    return list(rows.values())


def path_for(root, row, phase):
    ident = row["source_id"]
    if phase == "thumbnails":
        return root / "thumbnails" / f"{ident}.img"
    if phase == "previews-960":
        suffix = Path(unquote(urlsplit(row["preview_url"]).path)).suffix.lower()
        return root / "previews_960" / f"{ident}{suffix}"
    suffix = Path(unquote(urlsplit(row["download_url"]).path)).suffix.lower()
    return root / "originals" / f"{ident}{suffix}"


def source_variant_key(row):
    title = row["title"].removeprefix("File:").rsplit(".", 1)[0].casefold()
    title = re.sub(r"\b(crop|cropped|rotated|detail|version)\b", "", title)
    title = re.sub(r"[\s_(-]+\d{1,2}\)?$", "", title)
    return row.get("author", "").casefold(), re.sub(r"[\W_]+", " ", title).strip()


def original_plan(root, rows, decisions, verified_ids, limit):
    eligible = []
    for row in rows:
        decision = decisions.get(row["source_id"], {})
        existing_status = decision.get("status", "candidate")
        if existing_status in {"rejected", "duplicate"}:
            continue
        title = row["title"].removeprefix("File:")
        if existing_status == "accepted":
            score = 100
        elif row["source_id"] in verified_ids:
            score = 90
        else:
            museum_accession = (
                "museum of art" in title.casefold() and re.search(r"\b\d{4}\.\d+\b", title)
            )
            if UNSUITABLE_TITLE.search(title) or museum_accession:
                continue
            title_match = CONTENTS_NEAR_DESK.findall(title)
            description_match = PREFERRED_VOLUME.search(row.get("description", ""))
            if not title_match and not description_match:
                continue
            score = (4 * bool(PREFERRED_VOLUME.search(title)) + min(6, len(title_match))
                     + 2 * bool(description_match)
                     + bool(PREFERRED_VOLUME.search(row.get("source_query", ""))))
        eligible.append((score, row))
    eligible.sort(key=lambda pair: (-pair[0], pair[1]["bytes"], pair[1]["source_id"]))
    hashes, titles, selected = set(), set(), []
    for _, row in eligible:
        source_hash = row["source_sha1"]
        variant = source_variant_key(row)
        if source_hash in hashes or variant in titles:
            continue
        hashes.add(source_hash)
        titles.add(variant)
        decision = decisions.get(row["source_id"], {})
        selected.append(dict(
            row, status=decision.get("status", "candidate"),
            reason=decision.get("reason", "Selected using Commons title and metadata"),
        ))
        if len(selected) >= limit:
            break
    write_json(root / "originals_selection.json", selected)
    return {row["source_id"]: row for row in selected}


def preview_url(row):
    thumbnail = urlsplit(row["thumbnail_url"])
    folder, name = thumbnail.path.rsplit("/", 1)
    preview, replacements = re.subn(r"(?<![0-9])[0-9]+px-", "960px-", name, count=1)
    if not replacements:
        return ""
    return urlunsplit(thumbnail._replace(path=f"{folder}/{preview}"))


def download_one(project, root, row, phase, cache_only=False, request_delay=0):
    target = path_for(root, row, phase)
    try:
        if phase == "thumbnails":
            download_image(row["thumbnail_url"], target)
            row.update(status="thumbnail_downloaded", thumbnail_path=target.relative_to(project).as_posix(), reason="")
        elif phase == "previews-960":
            download_image(row["preview_url"], target)
            row.update(status="preview_downloaded", preview_path=target.relative_to(project).as_posix(),
                       preview_sha256=file_hash(target), reason="Wikimedia standard-size preview")
        else:
            checks = dict(sha1=row["source_sha1"], size=row["bytes"])
            if cache_only and not valid_image(target, **checks):
                row.update(status="original_pending_download", image_path="", sha256="",
                           reason="Full-resolution asset absent from the local cache")
                return row
            if not cache_only:
                download_image(row["download_url"], target, request_delay=request_delay, **checks)
            status = "accepted" if row["status"] == "accepted" else "downloaded_pending_review"
            row.update(status=status, image_path=target.relative_to(project).as_posix(), sha256=file_hash(target))
    except (OSError, ValueError) as error:
        rate_limited = isinstance(error, HTTPError) and error.code == 429
        reason = str(error)
        if rate_limited:
            retry_after = error.headers.get("Retry-After", "absent")
            reason = f"{reason}. Retry-After header: {retry_after}"
        row.update(status=f"{phase}_rate_limited" if rate_limited else f"{phase}_error", reason=reason)
        if phase == "thumbnails":
            row["thumbnail_path"] = ""
        elif phase == "previews-960":
            row.update(preview_path="", preview_sha256="")
        else:
            row.update(image_path="", sha256="")
        print(f"{row['source_id']}: {phase}: {reason}", flush=True)
    return row


def apply_results(combined, rows, phase=""):
    for row in rows:
        ident = row["source_id"]
        existing = combined.get(ident, {})
        if phase != "originals" and existing.get("image_path") and not row.get("image_path"):
            continue
        if row["status"] == "originals_paused" and existing.get("image_path"):
            continue
        merged = {**existing, **row}
        if phase == "originals":
            merged["original_status"] = row["status"]
            if row["status"].startswith("original") and not merged.get("image_path") and merged.get("preview_path"):
                merged["status"] = "preview_downloaded"
        combined[ident] = merged
    seen_hashes = {}
    ordered = sorted(combined.values(), key=lambda row: row["status"] != "accepted")
    for row in ordered:
        if row["status"] not in {"accepted", "downloaded_pending_review"} or not row.get("sha256"):
            continue
        first = seen_hashes.setdefault(row["sha256"], row["source_id"])
        if first != row["source_id"]:
            row.update(status="duplicate", reason=f"Same SHA-256 as {first}")
    preview_hashes = {}
    for row in ordered:
        if row["status"] != "preview_downloaded" or not row.get("preview_sha256"):
            continue
        first = preview_hashes.setdefault(row["preview_sha256"], row["source_id"])
        if first != row["source_id"]:
            row.update(status="preview_duplicate", reason=f"Same 960 px preview SHA-256 as {first}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command_line(parser)
    parser.add_argument("--profile", default="scenes", choices=("scenes",))
    parser.add_argument("--phase", choices=("thumbnails", "originals", "previews-960"), default="thumbnails")
    parser.add_argument("--workers", choices=(1, 2, 3), type=int, default=3)
    parser.add_argument("--request-delay", type=float, default=0, help="Seconds to wait before each uncached full original")
    parser.add_argument("--all-batches", action="store_true", help="Download reviewed originals from every saved batch")
    parser.add_argument("--metadata-ranked", action="store_true", help="Choose a capped original-download plan by title and metadata")
    parser.add_argument("--cache-only", action="store_true", help="Verify and register downloaded originals without network requests")
    parser.add_argument("--manifest-only", action="store_true", help="Write the plan while another batch updates the registry")
    parser.add_argument("--seed-only", action="store_true", help="Only plan Wikimedia Commons files found in the pilot catalog")
    parser.add_argument("--page-id", action="append", help="Seed planning with an additional Commons page ID")
    parser.add_argument("--query", action="append", help="Set the exact Commons search query, repeat for more queries")
    parser.add_argument("--category", action="append", help="Discover files in a Commons category; repeat for more categories")
    parser.add_argument("--search-pages", type=int, default=2)
    parser.add_argument("--review-file", type=Path, help="CSV columns source_id,status,reason; only accepted selections download")
    args = parser.parse_args()
    if not 0 <= args.request_delay <= 60:
        parser.error("--request-delay must be between 0 and 60 seconds")
    if args.page_id and any(not re.fullmatch(r"[0-9]+", ident) for ident in args.page_id):
        parser.error("--page-id must be a positive numeric Commons page ID")
    project, root, manifest = paths(args, "commons")
    ranked_phase = args.mode == "download" and args.phase in {"originals", "previews-960"}
    if args.all_batches and not ranked_phase:
        parser.error("--all-batches requires download --phase originals or previews-960")
    if args.metadata_ranked and not ranked_phase:
        parser.error("--metadata-ranked requires download --phase originals or previews-960")
    if args.phase == "previews-960" and not args.metadata_ranked:
        parser.error("--phase previews-960 requires --metadata-ranked")
    if args.cache_only and (args.mode, args.phase) != ("download", "originals"):
        parser.error("--cache-only requires download --phase originals")
    if args.manifest_only and args.mode != "plan":
        parser.error("--manifest-only requires plan")
    manifests = sorted(root.glob("plan_*.json")) if args.all_batches else [manifest] if manifest.is_file() else []
    current_by_id = {}
    for batch in manifests:
        current_by_id.update(
            (row["source_id"], row) for row in json.loads(batch.read_text(encoding="utf-8"))["rows"]
        )
    current = list(current_by_id.values())
    registry = root / "registry.csv"
    combined = {row["source_id"]: row for row in read_csv(registry)}
    if args.mode == "plan":
        rows = [row for row in plan(args, project, manifest, current) if row["source_id"] not in combined]
        if args.manifest_only:
            print(f"Commons {args.batch}: {len(rows)} new candidate URLs recorded in {manifest.name}")
            return
    else:
        if not manifests:
            parser.error("run plan for this batch before downloading")
        for row in current:
            combined.setdefault(row["source_id"], row)
        if args.phase == "originals" and not args.metadata_ranked and (args.review_file is None or not args.review_file.is_file()):
            parser.error("provide a reviewed CSV to download full originals")
        decisions = {row["source_id"]: row for row in read_csv(args.review_file)} if args.review_file else {}
        if any(row["status"] not in {"accepted", "rejected", "duplicate"} for row in decisions.values()):
            parser.error("review status must be accepted, rejected, or duplicate")
        available = {row["source_id"] for row in current}
        if (unknown := decisions.keys() - available):
            parser.error(f"review IDs absent from this batch: {', '.join(sorted(unknown))}")
        if args.metadata_ranked:
            verified_ids = {row["source_id"] for row in combined.values() if row.get("image_path") and row.get("sha256")}
            selected = original_plan(root, current, decisions, verified_ids, args.limit or 200)
            decisions = {**{ident: row for ident, row in decisions.items() if row["status"] != "accepted"}, **selected}
        downloads, rows = [], []
        for row in current:
            previous = combined.get(row["source_id"], {})
            if previous.get("thumbnail_path"):
                row["thumbnail_path"] = previous["thumbnail_path"]
            if args.phase == "thumbnails":
                downloads.append(row)
            elif decision := decisions.get(row["source_id"]):
                row.update(status=decision["status"], reason=decision.get("reason", ""))
                if args.phase == "previews-960":
                    if not previous.get("image_path") and decision["status"] in {"accepted", "candidate"}:
                        scaled = preview_url(row)
                        if scaled:
                            downloads.append(dict(row, preview_url=scaled))
                    continue
                if decision["status"] in {"rejected", "duplicate"} and previous.get("image_path"):
                    row.update(image_path=previous["image_path"], sha256=previous["sha256"])
                (downloads if decision["status"] in {"accepted", "candidate"} else rows).append(row)
        if args.metadata_ranked:
            by_id = {row["source_id"]: row for row in downloads}
            downloads = [by_id[ident] for ident in selected if ident in by_id]
        if args.phase == "previews-960":
            write_json(root / "previews_960_selection.json", downloads)
        if args.phase == "originals" and args.request_delay:
            downloads.sort(key=lambda row: (
                not bool(combined[row["source_id"]].get("image_path")), row["bytes"], row["source_id"],
            ))
        stop = Event()

        def fetch_one(item):
            if stop.is_set():
                item.update(status=f"{args.phase}_paused", reason="Wikimedia HTTP 429; batch paused")
                return item
            result = download_one(project, root, item, args.phase, args.cache_only, args.request_delay)
            if args.phase != "thumbnails" and result["status"].endswith("_rate_limited"):
                stop.set()
            return result

        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            for completed, row in enumerate(executor.map(fetch_one, downloads), 1):
                rows.append(row)
                if completed % 20 == 0:
                    apply_results(combined, rows, args.phase)
                    write_csv(registry, combined.values())
                    print(f"Commons {args.batch}: processed {completed}/{len(downloads)} {args.phase} entries", flush=True)
        if args.phase == "thumbnails":
            contact_sheets(root / "review", [
                (row["source_id"], project / row["thumbnail_path"], row["title"].removeprefix("File:"))
                for row in rows if row.get("thumbnail_path") and valid_image(project / row["thumbnail_path"])
            ], args.batch)
    apply_results(combined, rows, args.phase if args.mode == "download" else "")
    write_csv(registry, combined.values())
    print(f"Commons {args.batch}: {len(combined)} found, "
          f"{sum(bool(r.get('thumbnail_path')) for r in combined.values())} thumbnails, "
          f"{sum(bool(r.get('preview_path')) for r in combined.values())} 960 px previews, "
          f"{sum(bool(r.get('image_path')) for r in combined.values())} originals, "
          f"{sum(r['status'] == 'accepted' for r in combined.values())} accepted scenes")


if __name__ == "__main__":
    main()
