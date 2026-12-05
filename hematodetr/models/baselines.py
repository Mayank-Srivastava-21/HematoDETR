"""CNN and external baseline wrappers: Faster R-CNN, YOLOv11s, and RF-DETR."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision.models import ResNet101_Weights
from torchvision.models.detection import (
    FasterRCNN,
    FasterRCNN_ResNet50_FPN_V2_Weights,
    fasterrcnn_resnet50_fpn_v2,
)
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


class FasterRCNNWrapper(nn.Module):
    """Wrapper unifying torchvision Faster R-CNN with 0-indexed class evaluation."""

    def __init__(self, model: FasterRCNN, backbone_name: str) -> None:
        super().__init__()
        self.model = model
        self.backbone_name = backbone_name

    def forward(
        self,
        images: list[torch.Tensor],
        targets: list[dict[str, torch.Tensor]] | None = None,
    ) -> Any:
        if self.training and targets is not None:
            return self.model(images, targets)
        return self.model(images)

    @torch.no_grad()
    def predict(
        self,
        images: list[torch.Tensor],
        orig_sizes: list[tuple[int, int]],
        input_size: int = 1024,
        score_threshold: float = 0.05,
    ) -> list[dict[str, torch.Tensor]]:
        """Predict pixel-space detections mapped back to original (H, W) and 0-indexed classes."""
        self.eval()
        raw_outputs = self.model(images)
        results: list[dict[str, torch.Tensor]] = []
        for pred, (orig_h, orig_w) in zip(raw_outputs, orig_sizes):
            scores = pred["scores"]
            keep = scores >= score_threshold
            boxes = pred["boxes"][keep].clone()
            boxes[:, 0::2] = boxes[:, 0::2] * (float(orig_w) / float(input_size))
            boxes[:, 1::2] = boxes[:, 1::2] * (float(orig_h) / float(input_size))
            # Shift labels back from 1-indexed torchvision convention to 0-indexed canonical IDs.
            labels = (pred["labels"][keep] - 1).clamp(min=0)
            results.append({"boxes": boxes, "scores": scores[keep], "labels": labels})
        return results

    def get_param_groups(
        self,
        backbone_lr: float = 1e-5,
        head_lr: float = 1e-4,
        weight_decay: float = 1e-4,
    ) -> list[dict[str, Any]]:
        backbone_ids = {id(p) for p in self.model.backbone.parameters()}
        backbone_params = [p for p in self.parameters() if p.requires_grad and id(p) in backbone_ids]
        head_params = [p for p in self.parameters() if p.requires_grad and id(p) not in backbone_ids]
        groups: list[dict[str, Any]] = []
        if backbone_params:
            groups.append({"params": backbone_params, "lr": backbone_lr, "weight_decay": weight_decay})
        if head_params:
            groups.append({"params": head_params, "lr": head_lr, "weight_decay": weight_decay})
        return groups


def build_faster_rcnn(
    backbone: str = "resnet50",
    num_classes: int = 3,
    image_size: int = 1024,
    pretrained: bool = True,
) -> FasterRCNNWrapper:
    """Instantiate Faster R-CNN with ResNet-50 FPN v2 or ResNet-101 FPN backbone."""
    key = backbone.strip().lower().replace("-", "_")
    total_classes = int(num_classes) + 1  # torchvision reserves class 0 for background.

    if key in ("resnet50", "faster_rcnn_r50"):
        weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
        model = fasterrcnn_resnet50_fpn_v2(
            weights=weights,
            min_size=image_size,
            max_size=image_size,
        )
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, total_classes)
        return FasterRCNNWrapper(model, backbone_name="resnet50")

    if key in ("resnet101", "faster_rcnn_r101"):
        weights = ResNet101_Weights.DEFAULT if pretrained else None
        fpn_backbone = resnet_fpn_backbone(
            backbone_name="resnet101",
            weights=weights,
            trainable_layers=5,
        )
        model = FasterRCNN(
            backbone=fpn_backbone,
            num_classes=total_classes,
            min_size=image_size,
            max_size=image_size,
        )
        return FasterRCNNWrapper(model, backbone_name="resnet101")

    raise ValueError(f"Unsupported Faster R-CNN backbone: {backbone!r}")


class YOLOv11sRunner:
    """Thin wrapper over Ultralytics YOLOv11s for training and unified test evaluation."""

    def __init__(self, weights: str = "yolo11s.pt") -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "ultralytics is required for YOLOv11s baselines. Install with: pip install ultralytics"
            ) from exc
        self.model = YOLO(weights)

    def train(
        self,
        data_yaml: str | Path,
        output_dir: str | Path,
        epochs: int = 100,
        batch_size: int = 24,
        image_size: int = 1024,
        device: str | int = 0,
        seed: int = 42,
    ) -> Path:
        out_path = Path(output_dir)
        results = self.model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=image_size,
            batch=batch_size,
            project=str(out_path.parent),
            name=out_path.name,
            device=device,
            seed=seed,
            exist_ok=True,
        )
        best_pt = Path(results.save_dir) / "weights" / "best.pt"
        return best_pt

    def predict_pil(
        self,
        image: Image.Image,
        image_size: int = 1024,
        conf: float = 0.001,
    ) -> dict[str, torch.Tensor]:
        """Run inference on an RGB PIL image and return xyxy boxes, scores, and labels."""
        np_img = np.asarray(image.convert("RGB"))
        preds = self.model.predict(source=np_img, imgsz=image_size, conf=conf, verbose=False)
        if not preds or preds[0].boxes is None or len(preds[0].boxes) == 0:
            return {
                "boxes": torch.zeros((0, 4), dtype=torch.float32),
                "scores": torch.zeros((0,), dtype=torch.float32),
                "labels": torch.zeros((0,), dtype=torch.long),
            }
        boxes_obj = preds[0].boxes
        return {
            "boxes": boxes_obj.xyxy.detach().cpu().to(torch.float32),
            "scores": boxes_obj.conf.detach().cpu().to(torch.float32),
            "labels": boxes_obj.cls.detach().cpu().to(torch.long),
        }


class RFDETRRunner:
    """Thin wrapper over Roboflow RF-DETR for COCO-exported TXL-PBC datasets."""

    def __init__(self, variant: str = "base", checkpoint_path: str | None = None) -> None:
        try:
            from rfdetr import RFDETRBase, RFDETRLarge
        except ImportError as exc:
            raise ImportError(
                "rfdetr is required for RF-DETR experiments. Install with: pip install rfdetr"
            ) from exc

        cls = RFDETRLarge if variant.lower() == "large" else RFDETRBase
        kwargs: dict[str, Any] = {}
        if checkpoint_path is not None:
            kwargs["pretrain_weights"] = checkpoint_path
        self.model = cls(**kwargs)

    def train(
        self,
        coco_dataset_dir: str | Path,
        output_dir: str | Path,
        epochs: int = 100,
        batch_size: int = 8,
        grad_accum_steps: int = 3,
        lr: float = 1e-4,
    ) -> None:
        self.model.train(
            dataset_dir=str(coco_dataset_dir),
            epochs=epochs,
            batch_size=batch_size,
            grad_accum_steps=grad_accum_steps,
            lr=lr,
            output_dir=str(output_dir),
        )

    def predict_pil(
        self,
        image: Image.Image,
        threshold: float = 0.05,
    ) -> dict[str, torch.Tensor]:
        """Run inference on an RGB PIL image and return standardized detection tensors."""
        detections = self.model.predict(image.convert("RGB"), threshold=threshold)
        if detections is None or len(detections.xyxy) == 0:
            return {
                "boxes": torch.zeros((0, 4), dtype=torch.float32),
                "scores": torch.zeros((0,), dtype=torch.float32),
                "labels": torch.zeros((0,), dtype=torch.long),
            }
        return {
            "boxes": torch.as_tensor(detections.xyxy, dtype=torch.float32),
            "scores": torch.as_tensor(detections.confidence, dtype=torch.float32),
            "labels": torch.as_tensor(detections.class_id, dtype=torch.long),
        }
