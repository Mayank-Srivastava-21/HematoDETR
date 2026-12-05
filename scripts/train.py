"""Train HematoDETR or baseline detectors (DETR, Deformable DETR, RF-DETR, YOLOv11s, Faster R-CNN)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hematodetr.data import (
    CANONICAL_CLASSES,
    BloodSmearTransform,
    TXLPBCDataset,
    detr_collate_fn,
    export_txl_pbc_to_coco,
    faster_rcnn_collate_fn,
)
from hematodetr.engine import (
    Trainer,
    collect_detr_predictions,
    collect_faster_rcnn_predictions,
    evaluate_detections,
)
from hematodetr.models import (
    HematoDetrCriterion,
    HungarianMatcher,
    RFDETRRunner,
    YOLOv11sRunner,
    build_detr_family_model,
    build_faster_rcnn,
)
from hematodetr.utils import box_cxcywh_to_xyxy, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train HematoDETR and baseline blood cell detectors.")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "hematodetr.yaml"))
    parser.add_argument("--data_dir", type=str, default=None, help="Override TXL-PBC root directory.")
    parser.add_argument("--output_dir", type=str, default=None, help="Directory for checkpoints and logs.")
    parser.add_argument(
        "--architecture",
        type=str,
        default=None,
        choices=[
            "rt_detr",
            "hematodetr",
            "detr",
            "deformable_detr",
            "rf_detr",
            "yolov11s",
            "faster_rcnn_r50",
            "faster_rcnn_r101",
        ],
    )
    parser.add_argument("--backbone", type=str, default=None, help="resnet50, resnet101, hgnetv2_b, hgnetv2_l, or native.")
    parser.add_argument("--pretrained_ckpt", type=str, default=None, help="Optional HF checkpoint or YOLO weights.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--grad_accum_steps", type=int, default=None)
    parser.add_argument("--train_fraction", type=float, default=None, help="Fraction of training images in (0, 1].")
    parser.add_argument("--disable_dynamic_weights", action="store_true", help="Ablation: uniform loss weights (Table 6).")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--coco_dir", type=str, default=None, help="Optional pre-exported COCO dataset dir for RF-DETR.")
    return parser.parse_args()


def _write_yolo_subset_yaml(
    data_dir: Path,
    train_ds: TXLPBCDataset,
    output_dir: Path,
) -> Path:
    """Create a data.yaml referencing the exact sampled training subset."""
    output_dir.mkdir(parents=True, exist_ok=True)
    subset_txt = output_dir / "train_subset.txt"
    subset_txt.write_text(
        "\n".join(str(p.resolve()) for p in train_ds.image_paths) + "\n",
        encoding="utf-8",
    )
    val_dir = data_dir / "images" / "val"
    if not val_dir.is_dir():
        val_dir = data_dir / "images" / "valid"
    test_dir = data_dir / "images" / "test"
    payload = {
        "train": str(subset_txt.resolve()),
        "val": str(val_dir.resolve()),
        "test": str(test_dir.resolve()),
        "nc": len(CANONICAL_CLASSES),
        "names": list(CANONICAL_CLASSES),
    }
    yaml_path = output_dir / "data_subset.yaml"
    with yaml_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False)
    return yaml_path


def _train_yolov11s(
    cfg: dict[str, Any],
    data_dir: Path,
    output_dir: Path,
    train_fraction: float,
    seed: int,
    device: torch.device,
    weights: str,
) -> None:
    image_size = int(cfg["dataset"]["image_size"])
    epochs = int(cfg["training"]["epochs"])
    batch_size = int(cfg["training"]["batch_size"])

    if 0.0 < train_fraction < 1.0:
        train_ds = TXLPBCDataset(data_dir, split="train", train_fraction=train_fraction, seed=seed, normalize=False)
        data_yaml = _write_yolo_subset_yaml(data_dir, train_ds, output_dir)
    else:
        data_yaml = data_dir / "data.yaml"
        if not data_yaml.exists():
            train_ds = TXLPBCDataset(data_dir, split="train", train_fraction=1.0, seed=seed, normalize=False)
            data_yaml = _write_yolo_subset_yaml(data_dir, train_ds, output_dir)

    runner = YOLOv11sRunner(weights=weights)
    yolo_device: str | int = 0 if device.type == "cuda" else "cpu"
    best_pt = runner.train(
        data_yaml=data_yaml,
        output_dir=output_dir,
        epochs=epochs,
        batch_size=batch_size,
        image_size=image_size,
        device=yolo_device,
        seed=seed,
    )

    eval_runner = YOLOv11sRunner(weights=str(best_pt))
    test_ds = TXLPBCDataset(data_dir, split="test", image_size=image_size, normalize=False)

    preds, gts = [], []
    for img_path in test_ds.image_paths:
        with Image.open(img_path) as img:
            orig_w, orig_h = img.size
            preds.append(eval_runner.predict_pil(img, image_size=image_size, conf=0.001))
            labels, boxes_cxcywh = test_ds._load_annotations(img_path)
            if boxes_cxcywh.numel() > 0:
                boxes_xyxy = box_cxcywh_to_xyxy(boxes_cxcywh).clamp(0.0, 1.0)
                boxes_px = boxes_xyxy * torch.tensor([orig_w, orig_h, orig_w, orig_h], dtype=torch.float32)
            else:
                boxes_px = torch.zeros((0, 4), dtype=torch.float32)
            gts.append({"boxes": boxes_px, "labels": labels})

    test_metrics = evaluate_detections(
        preds,
        gts,
        class_names=CANONICAL_CLASSES,
        score_threshold=float(cfg["evaluation"]["score_threshold"]),
        iou_threshold=float(cfg["evaluation"]["iou_threshold"]),
    )
    out_json = output_dir / "test_metrics.json"
    out_json.write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
    print(f"YOLOv11s test metrics saved to {out_json}: {test_metrics['overall']}")


def main() -> None:
    args = parse_args()
    with Path(args.config).open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    seed = args.seed if args.seed is not None else int(cfg.get("seed", 42))
    seed_everything(seed)

    if args.data_dir is not None:
        cfg["dataset"]["root_dir"] = args.data_dir
    if args.output_dir is not None:
        cfg["training"]["output_dir"] = args.output_dir
    if args.architecture is not None:
        cfg["model"]["architecture"] = args.architecture
    if args.backbone is not None:
        cfg["model"]["backbone"] = args.backbone
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = args.batch_size
    if args.grad_accum_steps is not None:
        cfg["training"]["grad_accum_steps"] = args.grad_accum_steps
    if args.train_fraction is not None:
        cfg["dataset"]["train_fraction"] = args.train_fraction
    if args.disable_dynamic_weights:
        cfg["loss"]["use_dynamic_weights"] = False

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    data_dir = Path(cfg["dataset"]["root_dir"])
    output_dir = Path(cfg["training"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    arch = cfg["model"]["architecture"].lower()
    backbone = cfg["model"]["backbone"]
    train_fraction = float(cfg["dataset"].get("train_fraction", 1.0))

    if arch == "yolov11s":
        _train_yolov11s(
            cfg=cfg,
            data_dir=data_dir,
            output_dir=output_dir,
            train_fraction=train_fraction,
            seed=seed,
            device=device,
            weights=args.pretrained_ckpt or "yolo11s.pt",
        )
        return

    if arch == "rf_detr":
        coco_dir = Path(args.coco_dir) if args.coco_dir else output_dir / "coco_dataset"
        if not (coco_dir / "train" / "_annotations.coco.json").exists():
            export_txl_pbc_to_coco(data_dir, coco_dir)
        rf_variant = "large" if "l" in backbone.lower() else "base"
        runner = RFDETRRunner(variant=rf_variant, checkpoint_path=args.pretrained_ckpt)
        runner.train(
            coco_dataset_dir=coco_dir,
            output_dir=output_dir,
            epochs=int(cfg["training"]["epochs"]),
            batch_size=min(8, int(cfg["training"]["batch_size"])),
            grad_accum_steps=max(1, int(cfg["training"]["batch_size"]) // 8),
            lr=float(cfg["training"]["head_lr"]),
        )
        return

    image_size = int(cfg["dataset"]["image_size"])
    num_workers = int(cfg["dataset"].get("num_workers", 4))
    is_faster_rcnn = arch in ("faster_rcnn_r50", "faster_rcnn_r101")
    normalize_inputs = not is_faster_rcnn

    train_tf = BloodSmearTransform(image_size=image_size, is_train=True, normalize=normalize_inputs)
    eval_tf = BloodSmearTransform(image_size=image_size, is_train=False, normalize=normalize_inputs)

    train_ds = TXLPBCDataset(
        root_dir=data_dir,
        split="train",
        image_size=image_size,
        transform=train_tf,
        train_fraction=train_fraction,
        seed=seed,
    )
    val_ds = TXLPBCDataset(root_dir=data_dir, split="val", image_size=image_size, transform=eval_tf)
    test_ds = TXLPBCDataset(root_dir=data_dir, split="test", image_size=image_size, transform=eval_tf)

    collate = faster_rcnn_collate_fn if is_faster_rcnn else detr_collate_fn
    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate,
    )

    if is_faster_rcnn:
        frcnn_backbone = "resnet101" if arch == "faster_rcnn_r101" else "resnet50"
        model = build_faster_rcnn(
            backbone=frcnn_backbone,
            num_classes=len(CANONICAL_CLASSES),
            image_size=image_size,
            pretrained=True,
        )
        criterion = None
        metadata = {
            "architecture": arch,
            "backbone": frcnn_backbone,
            "num_classes": len(CANONICAL_CLASSES),
            "image_size": image_size,
        }
    else:
        ckpt_override = args.pretrained_ckpt or cfg["model"].get("pretrained_rtdetr")
        model = build_detr_family_model(
            architecture=arch,
            backbone=backbone,
            num_classes=int(cfg["model"]["num_classes"]),
            pretrained_checkpoint=ckpt_override if arch in ("rt_detr", "hematodetr") else args.pretrained_ckpt,
            pretrained_backbone=bool(cfg["model"].get("pretrained_backbone", True)),
            freeze_backbone_batch_norms=bool(cfg["model"].get("freeze_backbone_batch_norms", False)),
        )

        if arch == "deformable_detr":
            criterion = None
        else:
            loss_cfg = cfg["loss"]
            hf_backbone_holder = getattr(model, "rtdetr", getattr(model, "detr", None))
            num_queries = (
                int(hf_backbone_holder.config.num_queries)
                if hf_backbone_holder is not None and hasattr(hf_backbone_holder, "config")
                else int(cfg["model"].get("num_queries", 300))
            )
            class_counts = train_ds.compute_class_counts(num_queries=num_queries)
            matcher = HungarianMatcher(
                cost_class=float(loss_cfg.get("matcher_cost_class", 1.0)),
                cost_bbox=float(loss_cfg.get("matcher_cost_bbox", 5.0)),
                cost_giou=float(loss_cfg.get("matcher_cost_giou", 2.0)),
                score_mode="softmax",
            )
            criterion = HematoDetrCriterion(
                num_classes=int(cfg["model"]["num_classes"]),
                matcher=matcher,
                class_counts=class_counts,
                use_dynamic_weights=bool(loss_cfg.get("use_dynamic_weights", True)),
                epsilon=float(loss_cfg.get("epsilon", 1e-6)),
                eos_coef=float(loss_cfg.get("eos_coef", 0.1)),
                cls_loss_coef=float(loss_cfg.get("cls_loss_coef", 1.0)),
                bbox_loss_coef=float(loss_cfg.get("bbox_loss_coef", 5.0)),
                giou_loss_coef=float(loss_cfg.get("giou_loss_coef", 0.0)),
                aux_loss_weight=float(loss_cfg.get("aux_loss_weight", 0.5)),
            )

        metadata = {
            "architecture": arch,
            "backbone": backbone,
            "num_classes": int(cfg["model"]["num_classes"]),
            "image_size": image_size,
            "pretrained_checkpoint": ckpt_override if arch in ("rt_detr", "hematodetr") else args.pretrained_ckpt,
            "use_dynamic_weights": bool(cfg["loss"].get("use_dynamic_weights", True)),
        }

    train_cfg = cfg["training"]
    eval_cfg = cfg["evaluation"]
    trainer = Trainer(
        model=model,
        criterion=criterion,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        output_dir=output_dir,
        class_names=CANONICAL_CLASSES,
        epochs=int(train_cfg["epochs"]),
        grad_accum_steps=int(train_cfg.get("grad_accum_steps", 1)),
        backbone_lr=float(train_cfg["backbone_lr"]),
        head_lr=float(train_cfg["head_lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
        warmup_steps=int(train_cfg["warmup_steps"]),
        grad_clip_norm=float(train_cfg["grad_clip_norm"]),
        amp=bool(train_cfg.get("amp", True)),
        early_stopping_patience=int(train_cfg.get("early_stopping_patience", 15)),
        eval_score_threshold=float(eval_cfg["score_threshold"]),
        eval_iou_threshold=float(eval_cfg["iou_threshold"]),
        image_size=image_size,
        is_faster_rcnn=is_faster_rcnn,
        metadata=metadata,
    )

    summary = trainer.fit()
    best_ckpt = torch.load(summary["checkpoint_path"], map_location="cpu", weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.to(device)

    if is_faster_rcnn:
        preds, gts = collect_faster_rcnn_predictions(model, test_loader, device=device, input_size=image_size)
    else:
        preds, gts = collect_detr_predictions(model, test_loader, device=device)

    test_metrics = evaluate_detections(
        preds,
        gts,
        class_names=CANONICAL_CLASSES,
        score_threshold=float(eval_cfg["score_threshold"]),
        iou_threshold=float(eval_cfg["iou_threshold"]),
    )
    out_json = output_dir / "test_metrics.json"
    out_json.write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
    print(f"Best validation mAP50: {summary['best_val_mAP50']:.4f}")
    print(f"Test metrics saved to {out_json}: {test_metrics['overall']}")


if __name__ == "__main__":
    main()
