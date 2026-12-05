"""Generate qualitative side-by-side blood cell detection figures (Figure 2 layout)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hematodetr.data import CANONICAL_CLASSES, BloodSmearTransform, TXLPBCDataset
from hematodetr.models import YOLOv11sRunner, build_detr_family_model
from hematodetr.utils import (
    box_cxcywh_to_xyxy,
    draw_detections_on_image,
    post_process_detections,
    save_comparison_grid,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize Ground Truth vs YOLOv11s vs HematoDETR detections.")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--hematodetr_ckpt", type=str, required=True)
    parser.add_argument("--yolo_ckpt", type=str, default=None)
    parser.add_argument("--num_images", type=int, default=3)
    parser.add_argument("--score_threshold", type=float, default=0.5)
    parser.add_argument("--image_size", type=int, default=1024)
    parser.add_argument("--output_path", type=str, default="./outputs/qualitative_comparison.png")
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    ckpt = torch.load(args.hematodetr_ckpt, map_location="cpu", weights_only=False)
    meta = ckpt.get("metadata", {})
    hemato_model = build_detr_family_model(
        architecture=meta.get("architecture", "rt_detr"),
        backbone=meta.get("backbone", "hgnetv2_l"),
        num_classes=int(meta.get("num_classes", len(CANONICAL_CLASSES))),
        pretrained_checkpoint=meta.get("pretrained_checkpoint"),
        pretrained_backbone=False,
    )
    hemato_model.load_state_dict(ckpt["model_state_dict"])
    hemato_model.to(device).eval()

    yolo_runner = YOLOv11sRunner(weights=args.yolo_ckpt) if args.yolo_ckpt else None

    tf = BloodSmearTransform(image_size=args.image_size, is_train=False, normalize=True)
    ds = TXLPBCDataset(args.data_dir, split="test", image_size=args.image_size, transform=tf)

    titles = ["Ground Truth", "YOLOv11s", "HematoDETR"] if yolo_runner else ["Ground Truth", "HematoDETR"]
    panels: list[dict[str, Image.Image]] = []

    count = min(args.num_images, len(ds))
    with torch.no_grad():
        for idx in range(count):
            img_t, target = ds[idx]
            img_path = Path(target["image_path"])
            with Image.open(img_path) as raw_img:
                rgb = raw_img.convert("RGB")
                orig_w, orig_h = rgb.size

                gt_boxes = target["boxes"]
                if gt_boxes.numel() > 0:
                    gt_xyxy = (box_cxcywh_to_xyxy(gt_boxes) * torch.tensor([orig_w, orig_h, orig_w, orig_h])).numpy()
                else:
                    gt_xyxy = gt_boxes.numpy()

                gt_vis = draw_detections_on_image(
                    rgb,
                    boxes=gt_xyxy,
                    labels=target["class_labels"].numpy(),
                    class_names=CANONICAL_CLASSES,
                    scores=None,
                )

                x = img_t.unsqueeze(0).to(device)
                mask = torch.ones((1, x.shape[2], x.shape[3]), dtype=torch.bool, device=device)
                outputs = hemato_model(pixel_values=x, pixel_mask=mask)
                decoded = post_process_detections(
                    logits=outputs["logits"],
                    pred_boxes=outputs["pred_boxes"],
                    target_sizes=target["orig_size"].unsqueeze(0).to(device),
                    score_mode=outputs.get("score_mode", "softmax"),
                    score_threshold=args.score_threshold,
                )[0]
                hemato_vis = draw_detections_on_image(
                    rgb,
                    boxes=decoded["boxes"].cpu().numpy(),
                    labels=decoded["labels"].cpu().numpy(),
                    class_names=CANONICAL_CLASSES,
                    scores=decoded["scores"].cpu().numpy(),
                    score_threshold=args.score_threshold,
                )

                row_dict = {"Ground Truth": gt_vis, "HematoDETR": hemato_vis}
                if yolo_runner is not None:
                    y_pred = yolo_runner.predict_pil(rgb, image_size=args.image_size, conf=args.score_threshold)
                    row_dict["YOLOv11s"] = draw_detections_on_image(
                        rgb,
                        boxes=y_pred["boxes"].numpy(),
                        labels=y_pred["labels"].numpy(),
                        class_names=CANONICAL_CLASSES,
                        scores=y_pred["scores"].numpy(),
                        score_threshold=args.score_threshold,
                    )
                panels.append(row_dict)

    out_path = save_comparison_grid(panels, titles, output_path=args.output_path)
    print(f"Saved qualitative comparison figure to {out_path}")


if __name__ == "__main__":
    main()
