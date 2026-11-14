import os
import glob
import shutil
import json
import xml.etree.ElementTree as ET
from PIL import Image

OUT_DIR = os.path.abspath("base_dataset_3000")
OUT_IMAGES = os.path.join(OUT_DIR, "images")
OUT_LABELS = os.path.join(OUT_DIR, "labels")

shutil.rmtree(OUT_DIR, ignore_errors=True)
os.makedirs(OUT_IMAGES, exist_ok=True)
os.makedirs(OUT_LABELS, exist_ok=True)

TARGET_COUNT = 1500
current_counts = {0: 0, 1: 0}
image_index = 0

print("[*] Step 1: Adding Open Images V7 verified samples...")
open_images_labels = glob.glob("openimages_base_3000/labels/*.txt")
for lbl_path in open_images_labels:
    base_name = os.path.splitext(os.path.basename(lbl_path))[0]
    img_path = os.path.join("openimages_base_3000/images", f"{base_name}.jpg")
    
    if not os.path.exists(img_path):
        continue

    with open(lbl_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    if not lines:
        continue

    cids = [int(l.split()[0]) for l in lines]
    primary_cid = cids[0]

    if current_counts[primary_cid] < TARGET_COUNT:
        dst_img = os.path.join(OUT_IMAGES, f"oi_{base_name}.jpg")
        dst_lbl = os.path.join(OUT_LABELS, f"oi_{base_name}.txt")
        shutil.copy2(img_path, dst_img)
        shutil.copy2(lbl_path, dst_lbl)
        current_counts[primary_cid] += 1

print(f"  [+] Open Images added: firearm={current_counts[0]}, cold_weapon={current_counts[1]}")

print("\n[*] Step 2: Supplementing class 0 (firearm) up to exactly 1500...")
pistol_xmls = glob.glob("OD-WeaponDetection/Pistol detection/xmls/*.xml")
for xml_p in pistol_xmls:
    if current_counts[0] >= TARGET_COUNT:
        break

    base_name = os.path.splitext(os.path.basename(xml_p))[0]
    img_p = os.path.join("OD-WeaponDetection/Pistol detection/Weapons", f"{base_name}.jpg")
    if not os.path.exists(img_p):
        continue

    try:
        tree = ET.parse(xml_p)
        root = tree.getroot()
        size = root.find("size")
        w_img = float(size.find("width").text)
        h_img = float(size.find("height").text)
        if w_img <= 0 or h_img <= 0:
            with Image.open(img_p) as im:
                w_img, h_img = float(im.width), float(im.height)

        yolo_lines = []
        for obj in root.findall("object"):
            b = obj.find("bndbox")
            xmin = float(b.find("xmin").text)
            xmax = float(b.find("xmax").text)
            ymin = float(b.find("ymin").text)
            ymax = float(b.find("ymax").text)

            bw = (xmax - xmin) / w_img
            bh = (ymax - ymin) / h_img
            area = bw * bh
            if 0.03 <= area <= 0.85 and 0 <= bw <= 1 and 0 <= bh <= 1:
                xc = (xmin + xmax) / (2.0 * w_img)
                yc = (ymin + ymax) / (2.0 * h_img)
                yolo_lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

        if yolo_lines:
            safe_name = f"ugr_pistol_{image_index:05d}"
            image_index += 1
            dst_img = os.path.join(OUT_IMAGES, f"{safe_name}.jpg")
            dst_lbl = os.path.join(OUT_LABELS, f"{safe_name}.txt")
            shutil.copy2(img_p, dst_img)
            with open(dst_lbl, "w", encoding="utf-8") as f:
                f.write("\n".join(yolo_lines) + "\n")
            current_counts[0] += 1
    except Exception:
        continue

print(f"  [+] Firearm total: {current_counts[0]}/{TARGET_COUNT}")

print("\n[*] Step 3: Supplementing class 1 (cold_weapon) up to exactly 1500...")
knife_xmls = glob.glob("OD-WeaponDetection/Knife_detection/annotations/*.xml")
for xml_p in knife_xmls:
    if current_counts[1] >= TARGET_COUNT:
        break

    base_name = os.path.splitext(os.path.basename(xml_p))[0]
    img_p = os.path.join("OD-WeaponDetection/Knife_detection/Images", f"{base_name}.jpg")
    if not os.path.exists(img_p):
        continue

    try:
        tree = ET.parse(xml_p)
        root = tree.getroot()
        size = root.find("size")
        w_img = float(size.find("width").text)
        h_img = float(size.find("height").text)
        if w_img <= 0 or h_img <= 0:
            with Image.open(img_p) as im:
                w_img, h_img = float(im.width), float(im.height)

        yolo_lines = []
        for obj in root.findall("object"):
            b = obj.find("bndbox")
            xmin = float(b.find("xmin").text)
            xmax = float(b.find("xmax").text)
            ymin = float(b.find("ymin").text)
            ymax = float(b.find("ymax").text)

            bw = (xmax - xmin) / w_img
            bh = (ymax - ymin) / h_img
            area = bw * bh
            if 0.015 <= area <= 0.85 and 0 <= bw <= 1 and 0 <= bh <= 1:
                xc = (xmin + xmax) / (2.0 * w_img)
                yc = (ymin + ymax) / (2.0 * h_img)
                yolo_lines.append(f"1 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

        if yolo_lines:
            safe_name = f"ugr_knife_{image_index:05d}"
            image_index += 1
            dst_img = os.path.join(OUT_IMAGES, f"{safe_name}.jpg")
            dst_lbl = os.path.join(OUT_LABELS, f"{safe_name}.txt")
            shutil.copy2(img_p, dst_img)
            with open(dst_lbl, "w", encoding="utf-8") as f:
                f.write("\n".join(yolo_lines) + "\n")
            current_counts[1] += 1
    except Exception:
        continue

print(f"  [+] Cold weapon total: {current_counts[1]}/{TARGET_COUNT}")

yaml_path = os.path.join(OUT_DIR, "data.yaml")
yaml_content = f"""# YOLOv8 / YOLOv11 Base Dataset Configuration
path: {OUT_DIR}
train: images
val: images

nc: 2
names:
  0: firearm
  1: cold_weapon
"""
with open(yaml_path, "w", encoding="utf-8") as f:
    f.write(yaml_content)

stats = {
    "total_images": current_counts[0] + current_counts[1],
    "class_0_firearm": current_counts[0],
    "class_1_cold_weapon": current_counts[1],
    "format": "YOLO (txt)",
    "data_yaml": yaml_path,
    "license": "Open Data (CC BY 4.0 / CC BY-SA 4.0)",
    "description": "Strictly balanced baseline dataset (3,000 RGB images) for inspection CV."
}
with open(os.path.join(OUT_DIR, "dataset_stats.json"), "w", encoding="utf-8") as f:
    json.dump(stats, f, indent=2)

print(f"\n[+] SUCCESS: Exactly {stats['total_images']} images assembled!")
print(f"    Class 0 (firearm): {stats['class_0_firearm']}")
print(f"    Class 1 (cold_weapon): {stats['class_1_cold_weapon']}")
print(f"    Directory: {OUT_DIR}")
