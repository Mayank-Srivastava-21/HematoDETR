"""Verify TXL-PBC splits, create 7:2:1 splits if unsplit, and optionally export COCO JSON."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hematodetr.data import (
    CANONICAL_CLASSES,
    TXLPBCDataset,
    create_txl_pbc_splits,
    export_txl_pbc_to_coco,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare and inspect TXL-PBC dataset splits.")
    parser.add_argument("--data_dir", type=str, required=True, help="Root directory of TXL-PBC.")
    parser.add_argument(
        "--source_dir",
        type=str,
        default=None,
        help="Optional flat directory (images/ + labels/) to split 7:2:1 into --data_dir.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--export_coco", action="store_true", help="Also export COCO JSON files.")
    parser.add_argument("--coco_dir", type=str, default=None, help="Output directory for COCO export.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)

    if args.source_dir is not None:
        counts = create_txl_pbc_splits(
            source_dir=args.source_dir,
            output_dir=data_dir,
            split_ratio=(0.7, 0.2, 0.1),
            seed=args.seed,
        )
        print(f"Created 7:2:1 splits at {data_dir}: {counts}")

    for split in ("train", "val", "test"):
        ds = TXLPBCDataset(root_dir=data_dir, split=split, normalize=False)
        counts = ds.compute_class_counts(num_queries=300)
        summary = ", ".join(
            f"{name}={int(counts[idx].item())}" for idx, name in enumerate(CANONICAL_CLASSES)
        )
        print(f"[{split}] images={len(ds)} | annotations: {summary}")

    if args.export_coco:
        coco_out = Path(args.coco_dir) if args.coco_dir else data_dir / "coco"
        exported = export_txl_pbc_to_coco(data_dir, coco_out)
        print(f"Exported COCO annotations to {coco_out}: { {k: str(v) for k, v in exported.items()} }")


if __name__ == "__main__":
    main()
