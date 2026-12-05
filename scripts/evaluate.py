"""Evaluate trained models on clean or noisy test splits and run Wilcoxon significance tests."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hematodetr.data import (
    CANONICAL_CLASSES,
    BloodSmearTransform,
    TXLPBCDataset,
    corrupt_pil_image,
    detr_collate_fn,
    faster_rcnn_collate_fn,
)
from hematodetr.engine import (
    collect_detr_predictions,
    collect_faster_rcnn_predictions,
    compute_per_image_map50,
    evaluate_detections,
    wilcoxon_signed_rank_test,
)
from hematodetr.models import (
    RFDETRRunner,
    YOLOv11sRunner,
    build_detr_family_model,
    build_faster_rcnn,
)
from hematodetr.utils.box_ops import box_cxcywh_to_xyxy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate HematoDETR and baselines on clean/noisy TXL-PBC.")
    parser.add_argument("--data_dir", type=str, required=True, help="Root directory of TXL-PBC.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint (.pt/.pth).")
    parser.add_argument("--architecture", type=str, default=None, help="Optional architecture override.")
    parser.add_argument("--backbone", type=str, default=None, help="Optional backbone override.")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--image_size", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--score_threshold", type=float, default=0.5)
    parser.add_argument("--iou_threshold", type=float, default=0.5)
    parser.add_argument(
        "--noise_type",
        type=str,
        default="clean",
        choices=["clean", "gaussian", "salt_pepper"],
    )
    parser.add_argument(
        "--noise_levels",
        type=float,
        nargs="+",
        default=[0.0],
        help="Noise sigma (gaussian) or density (salt_pepper), e.g. 0.05 0.10 0.15 0.20 0.25",
    )
    parser.add_argument(
        "--run_noise_suite",
        action="store_true",
        help="Run clean + all Gaussian (0.05..0.25) and Salt & Pepper (0.05..0.20) levels (Tables 3-4).",
    )
    parser.add_argument("--noise_seed", type=int, default=42)
    parser.add_argument("--compare_checkpoint", type=str, default=None, help="Second checkpoint for Wilcoxon test.")
    parser.add_argument("--compare_architecture", type=str, default=None)
    parser.add_argument("--compare_backbone", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="./outputs/eval")
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def _infer_model_info(
    checkpoint_path: str,
    arch_override: str | None,
    backbone_override: str | None,
) -> tuple[str, str, dict[str, Any]]:
    path = Path(checkpoint_path)
    if arch_override == "yolov11s":
        return "yolov11s", "yolo", {}
    if arch_override == "rf_detr":
        return "rf_detr", backbone_override or "base", {}

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        meta = ckpt.get("metadata", {})
        arch = arch_override or meta.get("architecture", "rt_detr")
        default_backbone = "resnet101" if arch == "faster_rcnn_r101" else ("resnet50" if arch == "faster_rcnn_r50" else "hgnetv2_l")
        backbone = backbone_override or meta.get("backbone", default_backbone)
        return arch, backbone, ckpt

    # Fallback for raw Ultralytics .pt checkpoints when --architecture is omitted.
    if isinstance(ckpt, dict) and ("model" in ckpt or "ema" in ckpt):
        return arch_override or "yolov11s", backbone_override or "yolo", {}

    raise ValueError(f"Unrecognized checkpoint format at {checkpoint_path}.")


def _run_single_condition(
    checkpoint_path: str,
    arch: str,
    backbone: str,
    ckpt_payload: dict[str, Any],
    data_dir: Path,
    split: str,
    image_size: int,
    batch_size: int,
    num_workers: int,
    score_threshold: float,
    iou_threshold: float,
    noise_type: str,
    noise_level: float,
    noise_seed: int,
    device: torch.device,
) -> tuple[dict[str, Any], Any]:
    if arch == "yolov11s":
        runner = YOLOv11sRunner(weights=checkpoint_path)
        ds = TXLPBCDataset(data_dir, split=split, image_size=image_size, normalize=False)
        preds, gts = [], []
        for idx, img_path in enumerate(ds.image_paths):
            with Image.open(img_path) as img:
                orig_w, orig_h = img.size
                corrupted = corrupt_pil_image(img, noise_type=noise_type, noise_level=noise_level, seed=noise_seed + idx)
                preds.append(runner.predict_pil(corrupted, image_size=image_size, conf=0.001))
                labels, boxes_cxcywh = ds._load_annotations(img_path)
                if boxes_cxcywh.numel() > 0:
                    boxes_xyxy = box_cxcywh_to_xyxy(boxes_cxcywh).clamp(0.0, 1.0)
                    boxes_px = boxes_xyxy * torch.tensor([orig_w, orig_h, orig_w, orig_h], dtype=torch.float32)
                else:
                    boxes_px = torch.zeros((0, 4), dtype=torch.float32)
                gts.append({"boxes": boxes_px, "labels": labels})
    elif arch == "rf_detr":
        variant = "large" if "l" in backbone.lower() else "base"
        runner = RFDETRRunner(variant=variant, checkpoint_path=checkpoint_path)
        ds = TXLPBCDataset(data_dir, split=split, image_size=image_size, normalize=False)
        preds, gts = [], []
        for idx, img_path in enumerate(ds.image_paths):
            with Image.open(img_path) as img:
                orig_w, orig_h = img.size
                corrupted = corrupt_pil_image(img, noise_type=noise_type, noise_level=noise_level, seed=noise_seed + idx)
                preds.append(runner.predict_pil(corrupted, threshold=0.001))
                labels, boxes_cxcywh = ds._load_annotations(img_path)
                if boxes_cxcywh.numel() > 0:
                    boxes_xyxy = box_cxcywh_to_xyxy(boxes_cxcywh).clamp(0.0, 1.0)
                    boxes_px = boxes_xyxy * torch.tensor([orig_w, orig_h, orig_w, orig_h], dtype=torch.float32)
                else:
                    boxes_px = torch.zeros((0, 4), dtype=torch.float32)
                gts.append({"boxes": boxes_px, "labels": labels})
    else:
        is_faster_rcnn = arch in ("faster_rcnn_r50", "faster_rcnn_r101")
        tf = BloodSmearTransform(
            image_size=image_size,
            is_train=False,
            normalize=not is_faster_rcnn,
            noise_type=noise_type,
            noise_level=noise_level,
            noise_seed=noise_seed,
        )
        ds = TXLPBCDataset(data_dir, split=split, image_size=image_size, transform=tf)
        collate = faster_rcnn_collate_fn if is_faster_rcnn else detr_collate_fn
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            collate_fn=collate,
        )

        if is_faster_rcnn:
            model = build_faster_rcnn(backbone=backbone, num_classes=len(CANONICAL_CLASSES), image_size=image_size, pretrained=False)
            model.load_state_dict(ckpt_payload["model_state_dict"])
            model.to(device)
            preds, gts = collect_faster_rcnn_predictions(model, loader, device=device, input_size=image_size)
        else:
            meta = ckpt_payload.get("metadata", {})
            model = build_detr_family_model(
                architecture=arch,
                backbone=backbone,
                num_classes=int(meta.get("num_classes", len(CANONICAL_CLASSES))),
                pretrained_checkpoint=meta.get("pretrained_checkpoint"),
                pretrained_backbone=False,
            )
            model.load_state_dict(ckpt_payload["model_state_dict"])
            model.to(device)
            preds, gts = collect_detr_predictions(model, loader, device=device)

    metrics = evaluate_detections(
        preds,
        gts,
        class_names=CANONICAL_CLASSES,
        score_threshold=score_threshold,
        iou_threshold=iou_threshold,
    )
    per_image = compute_per_image_map50(preds, gts, num_classes=len(CANONICAL_CLASSES), iou_threshold=iou_threshold)
    return metrics, per_image


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    arch_a, backbone_a, ckpt_a = _infer_model_info(args.checkpoint, args.architecture, args.backbone)
    if args.compare_checkpoint:
        arch_b, backbone_b, ckpt_b = _infer_model_info(
            args.compare_checkpoint, args.compare_architecture, args.compare_backbone
        )
    else:
        arch_b, backbone_b, ckpt_b = None, None, {}

    if args.run_noise_suite:
        conditions: list[tuple[str, float]] = [("clean", 0.0)]
        conditions.extend(("gaussian", s) for s in (0.05, 0.10, 0.15, 0.20, 0.25))
        conditions.extend(("salt_pepper", d) for d in (0.05, 0.10, 0.15, 0.20))
    else:
        conditions = [(args.noise_type, float(lvl)) for lvl in args.noise_levels]

    all_results: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []

    for noise_type, level in conditions:
        metrics_a, per_img_a = _run_single_condition(
            checkpoint_path=args.checkpoint,
            arch=arch_a,
            backbone=backbone_a,
            ckpt_payload=ckpt_a,
            data_dir=data_dir,
            split=args.split,
            image_size=args.image_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            score_threshold=args.score_threshold,
            iou_threshold=args.iou_threshold,
            noise_type=noise_type,
            noise_level=level,
            noise_seed=args.noise_seed,
            device=device,
        )

        entry: dict[str, Any] = {
            "noise_type": noise_type,
            "noise_level": level,
            "model": f"{arch_a}:{backbone_a}",
            "metrics": metrics_a,
        }
        overall = metrics_a["overall"]
        print(
            f"[{noise_type} level={level:.2f}] {arch_a}({backbone_a}) | "
            f"mAP50={overall['mAP50']:.4f} | mAP50-95={overall['mAP50-95']:.4f} | "
            f"P={overall['precision']:.4f} | R={overall['recall']:.4f} | F1={overall['f1']:.4f}"
        )
        csv_rows.append(
            {
                "noise_type": noise_type,
                "noise_level": level,
                "model": f"{arch_a}:{backbone_a}",
                **{k: round(v, 5) for k, v in overall.items()},
                "platelet_mAP50": round(metrics_a["per_class"]["Platelet"]["mAP50"], 5),
                "platelet_recall": round(metrics_a["per_class"]["Platelet"]["recall"], 5),
            }
        )

        if args.compare_checkpoint and arch_b is not None and backbone_b is not None:
            metrics_b, per_img_b = _run_single_condition(
                checkpoint_path=args.compare_checkpoint,
                arch=arch_b,
                backbone=backbone_b,
                ckpt_payload=ckpt_b,
                data_dir=data_dir,
                split=args.split,
                image_size=args.image_size,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                score_threshold=args.score_threshold,
                iou_threshold=args.iou_threshold,
                noise_type=noise_type,
                noise_level=level,
                noise_seed=args.noise_seed,
                device=device,
            )
            wilcoxon_res = wilcoxon_signed_rank_test(per_img_a, per_img_b, alpha=0.05)
            entry["comparison"] = {
                "model": f"{arch_b}:{backbone_b}",
                "metrics": metrics_b,
                "wilcoxon": wilcoxon_res,
            }
            print(
                f"  vs {arch_b}({backbone_b}): mAP50={metrics_b['overall']['mAP50']:.4f} | "
                f"Wilcoxon p={wilcoxon_res['p_value']:.4e} (significant={wilcoxon_res['significant']})"
            )

        all_results.append(entry)

    (out_dir / "evaluation_results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    if csv_rows:
        with (out_dir / "evaluation_results.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)


if __name__ == "__main__":
    main()
