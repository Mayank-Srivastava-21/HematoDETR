"""Benchmark batch-size-1 single-image inference latency (ms/image and FPS, Section 4.7)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hematodetr.data import CANONICAL_CLASSES, BloodSmearTransform, TXLPBCDataset
from hematodetr.models import YOLOv11sRunner, build_detr_family_model, build_faster_rcnn


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark single-image inference time across the test split.")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--architecture", type=str, default=None)
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--image_size", type=int, default=1024)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    if args.architecture == "yolov11s":
        runner = YOLOv11sRunner(weights=args.checkpoint)
        ds = TXLPBCDataset(args.data_dir, split="test", image_size=args.image_size, normalize=False)
        pil_images = [Image.open(p).convert("RGB").resize((args.image_size, args.image_size)) for p in ds.image_paths]

        for img in pil_images[: min(args.warmup, len(pil_images))]:
            runner.predict_pil(img, image_size=args.image_size)

        latencies_ms: list[float] = []
        for img in pil_images:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            runner.predict_pil(img, image_size=args.image_size)
            if device.type == "cuda":
                torch.cuda.synchronize()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    else:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        meta = ckpt.get("metadata", {})
        arch = args.architecture or meta.get("architecture", "rt_detr")
        backbone = args.backbone or meta.get("backbone", "hgnetv2_l")
        is_faster_rcnn = arch in ("faster_rcnn_r50", "faster_rcnn_r101")

        if is_faster_rcnn:
            model = build_faster_rcnn(backbone=backbone, num_classes=len(CANONICAL_CLASSES), image_size=args.image_size, pretrained=False)
        else:
            model = build_detr_family_model(
                architecture=arch,
                backbone=backbone,
                num_classes=int(meta.get("num_classes", len(CANONICAL_CLASSES))),
                pretrained_checkpoint=meta.get("pretrained_checkpoint"),
                pretrained_backbone=False,
            )
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device).eval()

        tf = BloodSmearTransform(image_size=args.image_size, is_train=False, normalize=not is_faster_rcnn)
        ds = TXLPBCDataset(args.data_dir, split="test", image_size=args.image_size, transform=tf)

        with torch.no_grad():
            for idx in range(min(args.warmup, len(ds))):
                img_t, _ = ds[idx]
                if is_faster_rcnn:
                    model([img_t.to(device)])
                else:
                    x = img_t.unsqueeze(0).to(device)
                    mask = torch.ones((1, x.shape[2], x.shape[3]), dtype=torch.bool, device=device)
                    model(pixel_values=x, pixel_mask=mask)

            latencies_ms = []
            for idx in range(len(ds)):
                img_t, _ = ds[idx]
                if is_faster_rcnn:
                    inp = [img_t.to(device)]
                else:
                    x = img_t.unsqueeze(0).to(device)
                    mask = torch.ones((1, x.shape[2], x.shape[3]), dtype=torch.bool, device=device)

                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                if is_faster_rcnn:
                    model(inp)
                else:
                    model(pixel_values=x, pixel_mask=mask)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    mean_ms = float(np.mean(latencies_ms))
    std_ms = float(np.std(latencies_ms))
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0
    print(f"Tested {len(latencies_ms)} images (batch_size=1, device={device}):")
    print(f"Latency: {mean_ms:.2f} +/- {std_ms:.2f} ms/image ({fps:.1f} FPS)")


if __name__ == "__main__":
    main()
