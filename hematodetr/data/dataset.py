"""TXL-PBC peripheral blood smear dataset loader and split helpers."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import Dataset

from hematodetr.data.transforms import BloodSmearTransform
from hematodetr.utils.box_ops import box_cxcywh_to_xyxy

CANONICAL_CLASSES: tuple[str, str, str] = ("WBC", "RBC", "Platelet")

_CLASS_ALIASES: dict[str, int] = {
    "wbc": 0,
    "white blood cell": 0,
    "white_blood_cell": 0,
    "rbc": 1,
    "red blood cell": 1,
    "red_blood_cell": 1,
    "platelet": 2,
    "platelets": 2,
    "pc": 2,
}

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _resolve_raw_class_map(root_dir: Path) -> dict[int, int]:
    """Map class IDs in data.yaml (if present) to canonical (WBC=0, RBC=1, Platelet=2)."""
    yaml_path = root_dir / "data.yaml"
    if not yaml_path.exists():
        return {0: 0, 1: 1, 2: 2}

    with yaml_path.open("r", encoding="utf-8") as handle:
        data_cfg = yaml.safe_load(handle) or {}

    names = data_cfg.get("names")
    if isinstance(names, dict):
        items = sorted((int(k), str(v)) for k, v in names.items())
    elif isinstance(names, list):
        items = list(enumerate(str(v) for v in names))
    else:
        return {0: 0, 1: 1, 2: 2}

    mapping: dict[int, int] = {}
    for raw_idx, raw_name in items:
        norm = raw_name.strip().lower()
        if norm in _CLASS_ALIASES:
            mapping[raw_idx] = _CLASS_ALIASES[norm]
        elif 0 <= raw_idx < len(CANONICAL_CLASSES):
            mapping[raw_idx] = raw_idx
    return mapping or {0: 0, 1: 1, 2: 2}


def _find_split_dirs(root_dir: Path, split: str) -> tuple[Path, Path]:
    """Locate image and label directories for a split, handling val/valid conventions."""
    candidates = [split]
    if split == "val":
        candidates.append("valid")
    elif split == "valid":
        candidates.append("val")

    for name in candidates:
        img_dir = root_dir / "images" / name
        lbl_dir = root_dir / "labels" / name
        if img_dir.is_dir() and lbl_dir.is_dir():
            return img_dir, lbl_dir

    raise FileNotFoundError(
        f"Could not find images/{split} and labels/{split} under {root_dir}. "
        "Run scripts/prepare_dataset.py first if your dataset is unsplit."
    )


def create_txl_pbc_splits(
    source_dir: str | Path,
    output_dir: str | Path,
    split_ratio: Sequence[float] = (0.7, 0.2, 0.1),
    seed: int = 42,
    copy_files: bool = True,
) -> dict[str, int]:
    """Split a flat TXL-PBC directory (images/ + labels/) into 7:2:1 train/val/test."""
    src = Path(source_dir)
    dst = Path(output_dir)

    if len(split_ratio) != 3 or abs(sum(split_ratio) - 1.0) > 1e-4:
        raise ValueError(f"split_ratio must sum to 1.0 across (train, val, test), got {split_ratio}")

    src_images = src / "images" if (src / "images").is_dir() else src
    src_labels = src / "labels" if (src / "labels").is_dir() else src

    image_paths = sorted(p for p in src_images.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS)
    if not image_paths:
        raise FileNotFoundError(f"No images found in {src_images}")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(image_paths))

    n_total = len(image_paths)
    n_train = int(round(n_total * split_ratio[0]))
    n_val = int(round(n_total * split_ratio[1]))

    splits = {
        "train": [image_paths[i] for i in indices[:n_train]],
        "val": [image_paths[i] for i in indices[n_train : n_train + n_val]],
        "test": [image_paths[i] for i in indices[n_train + n_val :]],
    }

    counts: dict[str, int] = {}
    for split_name, files in splits.items():
        img_out = dst / "images" / split_name
        lbl_out = dst / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for img_path in files:
            lbl_path = src_labels / f"{img_path.stem}.txt"
            target_img = img_out / img_path.name
            target_lbl = lbl_out / f"{img_path.stem}.txt"
            if copy_files:
                shutil.copy2(img_path, target_img)
                if lbl_path.exists():
                    shutil.copy2(lbl_path, target_lbl)
                else:
                    target_lbl.write_text("", encoding="utf-8")
            else:
                if not target_img.exists():
                    target_img.symlink_to(img_path.resolve())
                if lbl_path.exists() and not target_lbl.exists():
                    target_lbl.symlink_to(lbl_path.resolve())
                elif not target_lbl.exists():
                    target_lbl.write_text("", encoding="utf-8")

        counts[split_name] = len(files)

    yaml_out = dst / "data.yaml"
    if not yaml_out.exists():
        yaml_payload = {
            "path": str(dst.resolve()),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "nc": len(CANONICAL_CLASSES),
            "names": list(CANONICAL_CLASSES),
        }
        with yaml_out.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(yaml_payload, handle, sort_keys=False)

    return counts


class TXLPBCDataset(Dataset):
    """PyTorch Dataset for TXL-PBC peripheral blood smear object detection."""

    def __init__(
        self,
        root_dir: str | Path,
        split: str = "train",
        image_size: int = 1024,
        transform: BloodSmearTransform | None = None,
        train_fraction: float = 1.0,
        seed: int = 42,
        normalize: bool = True,
    ) -> None:
        super().__init__()
        self.root_dir = Path(root_dir)
        self.split = split
        self.image_size = int(image_size)
        self.class_names = CANONICAL_CLASSES
        self.raw_class_map = _resolve_raw_class_map(self.root_dir)

        self.images_dir, self.labels_dir = _find_split_dirs(self.root_dir, split)
        all_images = sorted(
            p for p in self.images_dir.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
        )
        if not all_images:
            raise FileNotFoundError(f"No images found in {self.images_dir}")

        if split == "train" and 0.0 < train_fraction < 1.0:
            rng = np.random.default_rng(seed)
            n_keep = max(1, int(round(len(all_images) * train_fraction)))
            chosen = sorted(rng.choice(len(all_images), size=n_keep, replace=False).tolist())
            self.image_paths = [all_images[i] for i in chosen]
        else:
            self.image_paths = all_images

        if transform is not None:
            self.transform = transform
        else:
            self.transform = BloodSmearTransform(
                image_size=self.image_size,
                is_train=(split == "train"),
                normalize=normalize,
            )

    def __len__(self) -> int:
        return len(self.image_paths)

    def _load_annotations(self, image_path: Path) -> tuple[torch.Tensor, torch.Tensor]:
        label_path = self.labels_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            return torch.zeros((0,), dtype=torch.long), torch.zeros((0, 4), dtype=torch.float32)

        labels: list[int] = []
        boxes: list[list[float]] = []

        with label_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                raw_cls = int(float(parts[0]))
                if raw_cls not in self.raw_class_map:
                    continue
                cx, cy, w, h = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
                cx = min(max(cx, 0.0), 1.0)
                cy = min(max(cy, 0.0), 1.0)
                w = min(max(w, 0.0), 1.0)
                h = min(max(h, 0.0), 1.0)
                if w <= 1e-6 or h <= 1e-6:
                    continue
                labels.append(self.raw_class_map[raw_cls])
                boxes.append([cx, cy, w, h])

        if not boxes:
            return torch.zeros((0,), dtype=torch.long), torch.zeros((0, 4), dtype=torch.float32)

        return torch.tensor(labels, dtype=torch.long), torch.tensor(boxes, dtype=torch.float32)

    def compute_class_counts(self, num_queries: int = 300) -> torch.Tensor:
        """Count ground-truth cell instances and unmatched background slots (Eq. 1)."""
        counts = torch.zeros(len(self.class_names) + 1, dtype=torch.float64)
        for img_path in self.image_paths:
            labels, _ = self._load_annotations(img_path)
            for cls_id in range(len(self.class_names)):
                counts[cls_id] += int((labels == cls_id).sum().item())
            bg_slots = max(0, num_queries - len(labels))
            counts[-1] += bg_slots
        return counts

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict[str, Any]]:
        img_path = self.image_paths[idx]
        with Image.open(img_path) as img:
            orig_w, orig_h = img.size
            class_labels, boxes_cxcywh = self._load_annotations(img_path)
            pixel_values, boxes_cxcywh = self.transform(img, boxes_cxcywh, sample_index=idx)

        target = {
            "class_labels": class_labels,
            "boxes": boxes_cxcywh,
            "orig_size": torch.tensor([orig_h, orig_w], dtype=torch.long),
            "image_id": torch.tensor([idx], dtype=torch.long),
            "image_path": str(img_path),
        }
        return pixel_values, target


def detr_collate_fn(batch: list[tuple[torch.Tensor, dict[str, Any]]]) -> dict[str, Any]:
    """Collate resized images and variable-length detection targets for DETR models."""
    pixel_values = torch.stack([item[0] for item in batch], dim=0)
    bsz, _, height, width = pixel_values.shape
    pixel_mask = torch.ones((bsz, height, width), dtype=torch.bool)
    labels = [item[1] for item in batch]
    return {
        "pixel_values": pixel_values,
        "pixel_mask": pixel_mask,
        "labels": labels,
    }


def faster_rcnn_collate_fn(
    batch: list[tuple[torch.Tensor, dict[str, Any]]],
) -> tuple[list[torch.Tensor], list[dict[str, Any]]]:
    """Collate resized [0, 1] images and 1-indexed pixel xyxy targets for torchvision Faster R-CNN."""
    images: list[torch.Tensor] = []
    targets: list[dict[str, Any]] = []

    for img_tensor, target in batch:
        _, height, width = img_tensor.shape
        images.append(img_tensor)
        boxes_cxcywh = target["boxes"]
        if boxes_cxcywh.numel() > 0:
            boxes_xyxy = box_cxcywh_to_xyxy(boxes_cxcywh)
            scale = torch.tensor([width, height, width, height], dtype=torch.float32)
            boxes_px = boxes_xyxy * scale
            # Ensure positive box width/height in pixel space for torchvision RoIAlign.
            boxes_px[:, 0::2] = boxes_px[:, 0::2].clamp(0.0, float(width))
            boxes_px[:, 1::2] = boxes_px[:, 1::2].clamp(0.0, float(height))
            valid = (boxes_px[:, 2] > boxes_px[:, 0] + 1.0) & (boxes_px[:, 3] > boxes_px[:, 1] + 1.0)
            boxes_px = boxes_px[valid]
            # Torchvision reserves label 0 for background, so foreground classes shift by +1.
            labels_1idx = target["class_labels"][valid] + 1
        else:
            boxes_px = torch.zeros((0, 4), dtype=torch.float32)
            labels_1idx = torch.zeros((0,), dtype=torch.long)

        targets.append(
            {
                "boxes": boxes_px,
                "labels": labels_1idx,
                "orig_size": target["orig_size"],
                "image_id": target["image_id"],
                "image_path": target["image_path"],
            }
        )

    return images, targets
