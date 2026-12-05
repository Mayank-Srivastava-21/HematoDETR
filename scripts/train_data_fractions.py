"""Run limited training data experiments across fractions (15%, 30%, 50%, 75%, 90%) for Table 5."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark data efficiency across training fractions.")
    parser.add_argument("--data_dir", type=str, required=True, help="Root directory of TXL-PBC.")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "hematodetr.yaml"))
    parser.add_argument(
        "--architecture",
        type=str,
        default="rt_detr",
        choices=["rt_detr", "yolov11s", "detr", "deformable_detr", "faster_rcnn_r50"],
    )
    parser.add_argument("--backbone", type=str, default="hgnetv2_l")
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.15, 0.30, 0.50, 0.75, 0.90])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=24)
    parser.add_argument("--output_dir", type=str, default="./outputs/data_efficiency")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_out = Path(args.output_dir)
    base_out.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, object]] = []

    for frac in args.fractions:
        pct = int(round(frac * 100))
        run_dir = base_out / f"{args.architecture}_{args.backbone}_frac{pct}"
        cmd = [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "train.py"),
            "--config",
            args.config,
            "--data_dir",
            args.data_dir,
            "--architecture",
            args.architecture,
            "--backbone",
            args.backbone,
            "--train_fraction",
            str(frac),
            "--epochs",
            str(args.epochs),
            "--batch_size",
            str(args.batch_size),
            "--output_dir",
            str(run_dir),
            "--seed",
            str(args.seed),
        ]
        print(f"Running training fraction {pct}%: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)

        metrics_path = run_dir / "test_metrics.json"
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))["overall"]
            summary_rows.append(
                {
                    "fraction": frac,
                    "architecture": args.architecture,
                    "backbone": args.backbone,
                    "mAP50": round(metrics["mAP50"], 5),
                    "mAP50_95": round(metrics["mAP50-95"], 5),
                    "precision": round(metrics["precision"], 5),
                    "recall": round(metrics["recall"], 5),
                    "f1": round(metrics["f1"], 5),
                }
            )

    if summary_rows:
        csv_path = base_out / f"summary_{args.architecture}_{args.backbone}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"Saved data-efficiency summary to {csv_path}")


if __name__ == "__main__":
    main()
