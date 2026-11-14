import os
import sys
import csv
import io
import time
import json
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image

TARGET_CLASSES = {
    "/m/0gxl3": {"name": "Handgun", "class_id": 0},
    "/m/04ctx": {"name": "Knife", "class_id": 1},
    "/m/058qzx": {"name": "Kitchen knife", "class_id": 1},
}

CLASS_QUOTA = {
    0: 1500,  # firearm
    1: 1500,  # cold_weapon
}

AREA_MIN = 0.10
AREA_MAX = 0.80

BBOX_CSV_URL = "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv"
IMG_BASE_URL = "https://s3.amazonaws.com/open-images-dataset/train/{image_id}.jpg"

OUTPUT_DIR = os.path.abspath("openimages_base_3000")
IMAGES_DIR = os.path.join(OUTPUT_DIR, "images")
LABELS_DIR = os.path.join(OUTPUT_DIR, "labels")


def parse_and_collect_metadata():
    print(f"[*] Connecting to Open Images train annotations stream...")
    print(f"    URL: {BBOX_CSV_URL}")
    print(f"    Target classes: {list(TARGET_CLASSES.keys())}")
    print(f"    Quota per class ID: {CLASS_QUOTA}")
    print(f"    BBox Area filter: {AREA_MIN:.2f} <= Area <= {AREA_MAX:.2f}\n")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(IMAGES_DIR, exist_ok=True)
    os.makedirs(LABELS_DIR, exist_ok=True)

    selected_images = {}
    class_counts = {0: 0, 1: 0}
    
    image_primary_class = {}

    response = requests.get(BBOX_CSV_URL, stream=True, timeout=60)
    response.raise_for_status()

    lines = response.iter_lines(chunk_size=128 * 1024, decode_unicode=True)
    header = next(lines)
    header_fields = [f.strip() for f in header.split(",")]
    
    col_map = {col: i for i, col in enumerate(header_fields)}
    req_cols = ["ImageID", "LabelName", "XMin", "XMax", "YMin", "YMax", "IsGroupOf", "IsDepiction"]
    for c in req_cols:
        if c not in col_map:
            raise ValueError(f"Missing column {c} in CSV header: {header_fields}")

    idx_img = col_map["ImageID"]
    idx_label = col_map["LabelName"]
    idx_xmin = col_map["XMin"]
    idx_xmax = col_map["XMax"]
    idx_ymin = col_map["YMin"]
    idx_ymax = col_map["YMax"]
    idx_group = col_map["IsGroupOf"]
    idx_depict = col_map["IsDepiction"]

    lines_processed = 0
    t0 = time.time()

    for line in lines:
        if not line:
            continue
        lines_processed += 1
        if lines_processed % 200000 == 0:
            elapsed = time.time() - t0
            print(f"  [Scan] Processed {lines_processed:,} lines... Selected: firearm={class_counts[0]}/{CLASS_QUOTA[0]}, cold_weapon={class_counts[1]}/{CLASS_QUOTA[1]} ({elapsed:.1f}s)")

        if not any(mid in line for mid in TARGET_CLASSES):
            continue

        parts = [p.strip() for p in line.split(",")]
        if len(parts) <= max(col_map.values()):
            continue

        label_mid = parts[idx_label]
        if label_mid not in TARGET_CLASSES:
            continue

        is_group = parts[idx_group]
        is_depict = parts[idx_depict]
        if is_group != "0" or is_depict != "0":
            continue

        try:
            xmin = float(parts[idx_xmin])
            xmax = float(parts[idx_xmax])
            ymin = float(parts[idx_ymin])
            ymax = float(parts[idx_ymax])
        except ValueError:
            continue

        w = xmax - xmin
        h = ymax - ymin
        area = w * h
        if not (AREA_MIN <= area <= AREA_MAX):
            continue

        cid = TARGET_CLASSES[label_mid]["class_id"]
        img_id = parts[idx_img]

        x_center = (xmin + xmax) / 2.0
        y_center = (ymin + ymax) / 2.0

        bbox_yolo = (cid, x_center, y_center, w, h)

        if img_id in selected_images:
            selected_images[img_id].append(bbox_yolo)
        else:
            if class_counts[cid] < CLASS_QUOTA[cid]:
                selected_images[img_id] = [bbox_yolo]
                class_counts[cid] += 1
                image_primary_class[img_id] = cid

        if class_counts[0] >= CLASS_QUOTA[0] and class_counts[1] >= CLASS_QUOTA[1]:
            print("\n[+] Reached required quota for all classes!")
            break

    print(f"\n[+] Scan finished in {time.time() - t0:.1f}s.")
    print(f"    Total unique images collected: {len(selected_images)}")
    print(f"    firearm images: {sum(1 for cid in image_primary_class.values() if cid == 0)}")
    print(f"    cold_weapon images: {sum(1 for cid in image_primary_class.values() if cid == 1)}")

    manifest_path = os.path.join(OUTPUT_DIR, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(selected_images, f, indent=2)
    print(f"[+] Manifest saved to {manifest_path}")

    return selected_images


def download_single_image(img_id, bboxes, session):
    img_url = IMG_BASE_URL.format(image_id=img_id)
    img_path = os.path.join(IMAGES_DIR, f"{img_id}.jpg")
    label_path = os.path.join(LABELS_DIR, f"{img_id}.txt")

    if os.path.exists(img_path) and os.path.exists(label_path):
        return True, img_id

    for attempt in range(3):
        try:
            resp = session.get(img_url, timeout=15)
            if resp.status_code == 200:
                img = Image.open(io.BytesIO(resp.content))
                img.verify()
                
                with open(img_path, "wb") as f:
                    f.write(resp.content)
                
                with open(label_path, "w", encoding="utf-8") as f:
                    for cid, xc, yc, w, h in bboxes:
                        f.write(f"{cid} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")
                return True, img_id
            elif resp.status_code == 404:
                return False, f"{img_id}: 404 Not Found"
        except Exception as e:
            if attempt == 2:
                return False, f"{img_id}: {e}"
            time.sleep(1)

    return False, f"{img_id}: Failed after 3 attempts"


def download_all_images(selected_images, max_workers=16):
    print(f"\n[*] Starting parallel download of {len(selected_images)} images ({max_workers} threads)...")
    t0 = time.time()
    success_count = 0
    fail_count = 0

    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=max_workers, pool_maxsize=max_workers*2)
    session.mount("https://", adapter)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(download_single_image, img_id, bboxes, session): img_id 
                   for img_id, bboxes in selected_images.items()}
        
        for future in as_completed(futures):
            ok, msg = future.result()
            if ok:
                success_count += 1
            else:
                fail_count += 1
            
            total_done = success_count + fail_count
            if total_done % 100 == 0 or total_done == len(selected_images):
                print(f"  [Download] {total_done}/{len(selected_images)} complete ({success_count} ok, {fail_count} failed) in {time.time()-t0:.1f}s")

    print(f"\n[+] Download completed in {time.time() - t0:.1f}s!")
    print(f"    Successful: {success_count}")
    print(f"    Failed: {fail_count}")

    yaml_path = os.path.join(OUTPUT_DIR, "data.yaml")
    yaml_content = f"""# YOLOv8 / YOLOv11 Dataset Configuration
path: {OUTPUT_DIR}
train: images
val: images

nc: 2
names:
  0: firearm
  1: cold_weapon
"""
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_content)
    print(f"[+] YOLO data.yaml generated: {yaml_path}")


if __name__ == "__main__":
    images = parse_and_collect_metadata()
    download_all_images(images, max_workers=16)
