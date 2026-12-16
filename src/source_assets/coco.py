"""Selectively download the six requested COCO 2017 instance classes."""

from coco_lvis_common import Dataset, run


if __name__ == "__main__":
    run(Dataset(
        name="coco",
        classes=("book", "laptop", "cell phone", "keyboard", "backpack", "mouse"),
        annotation_url=(
            "http://images.cocodataset.org/"
            "annotations/annotations_trainval2017.zip"
        ),
        annotation_member="annotations/instances_{split}2017.json",
        annotation_license="CC BY 4.0",
    ))
