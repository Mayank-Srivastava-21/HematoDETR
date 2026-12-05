"""Export YOLO-formatted TXL-PBC splits to COCO JSON for RF-DETR and COCO tools."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from PIL import Image

from hematodetr.data.dataset import CANONICAL_CLASSES, TXLPBCDataset


def export_split_to_coco(
    root_dir: str | Path,
    split: str,
    output_dir: str | Path,
    start_category_id: int = 0,
    copy_images: bool = True,
) -> Path:
    """Convert one TXL-PBC split into a standalone COCO folder with _annotations.coco.json."""
    dataset = TXLPBCDataset(root_dir=root_dir, split=split, normalize=False)
    out_split = Path(output_dir)
    out_split.mkdir(parents=True, exist_ok=True)

    categories = [
        {"id": start_category_id + idx, "name": name, "supercategory": "blood_cell"}
        for idx, name in enumerate(CANONICAL_CLASSES)
    ]

    images_json: list[dict[str, Any]] = []
    annotations_json: list[dict[str, Any]] = []
    ann_id = 1

    for img_idx, img_path in enumerate(dataset.image_paths, start=1):
        with Image.open(img_path) as img:
            width, height = img.size

        dst_img = out_split / img_path.name
        if copy_images:
            shutil.copy2(img_path, dst_img)
        elif not dst_img.exists():
            dst_img.symlink_to(img_path.resolve())

        images_json.append(
            {
                "id": img_idx,
                "file_name": img_path.name,
                "width": width,
                "height": height,
            }
        )

        labels, boxes_cxcywh = dataset._load_annotations(img_path)
        for cls_tensor, box_tensor in zip(labels, boxes_cxcywh):
            cx, cy, bw, bh = [float(v) for v in box_tensor]
            abs_w = bw * width
            abs_h = bh * height
            x_min = (cx - 0.5 * bw) * width
            y_min = (cy - 0.5 * bh) * height
            annotations_json.append(
                {
                    "id": ann_id,
                    "image_id": img_idx,
                    "category_id": start_category_id + int(cls_tensor.item()),
                    "bbox": [round(x_min, 2), round(y_min, 2), round(abs_w, 2), round(abs_h, 2)],
                    "area": round(abs_w * abs_h, 2),
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    coco_payload = {
        "images": images_json,
        "annotations": annotations_json,
        "categories": categories,
    }
    ann_path = out_split / "_annotations.coco.json"
    with ann_path.open("w", encoding="utf-8") as handle:
        json.dump(coco_payload, handle, indent=2)

    return ann_path


def export_txl_pbc_to_coco(
    root_dir: str | Path,
    coco_root: str | Path,
    start_category_id: int = 0,
    copy_images: bool = True,
) -> dict[str, Path]:
    """Export train, val (as valid for RF-DETR), and test splits to COCO JSON format."""
    coco_base = Path(coco_root)
    split_map = {"train": "train", "val": "valid", "test": "test"}
    outputs: dict[str, Path] = {}
    for src_split, dst_split in split_map.items():
        outputs[dst_split] = export_split_to_coco(
            root_dir=root_dir,
            split=src_split,
            output_dir=coco_base / dst_split,
            start_category_id=start_category_id,
            copy_images=copy_images,
        )
    return outputs
