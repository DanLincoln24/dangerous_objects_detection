"""Selectively download LVIS v1 stationery annotations and their COCO photos."""

from coco_lvis_common import Dataset, run


if __name__ == "__main__":
    run(Dataset(
        name="lvis",
        classes=("pen", "pencil", "pencil_box", "pencil_sharpener", "notebook", "booklet"),
        annotation_url="https://dl.fbaipublicfiles.com/LVIS/lvis_v1_{split}.json.zip",
        annotation_member="lvis_v1_{split}.json",
        annotation_license="CC BY 4.0",
    ))
