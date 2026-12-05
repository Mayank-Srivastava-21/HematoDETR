"""Qualitative detection visualization matching Figure 2 color conventions."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Colors follow Section 4.3 / Figure 2: Blue=RBC, Green=WBC, Red=Platelet.
CLASS_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "WBC": (34, 177, 76),
    "RBC": (0, 114, 225),
    "Platelet": (225, 34, 34),
}


def draw_detections_on_image(
    image: Image.Image,
    boxes: np.ndarray,
    labels: np.ndarray,
    class_names: Sequence[str] = ("WBC", "RBC", "Platelet"),
    scores: np.ndarray | None = None,
    score_threshold: float = 0.5,
    box_width: int = 3,
    draw_labels: bool = True,
) -> Image.Image:
    """Render bounding boxes on a copy of the RGB blood smear image."""
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for idx, box in enumerate(boxes):
        if scores is not None and float(scores[idx]) < score_threshold:
            continue
        cls_idx = int(labels[idx])
        cls_name = class_names[cls_idx] if cls_idx < len(class_names) else f"Class_{cls_idx}"
        color = CLASS_COLORS_RGB.get(cls_name, (255, 165, 0))
        x1, y1, x2, y2 = [float(v) for v in box]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=box_width)

        if draw_labels:
            text = cls_name if scores is None else f"{cls_name} {scores[idx]:.2f}"
            bbox = draw.textbbox((x1, y1), text, font=font)
            text_h = bbox[3] - bbox[1]
            text_w = bbox[2] - bbox[0]
            top = max(0.0, y1 - text_h - 4)
            draw.rectangle([x1, top, x1 + text_w + 6, top + text_h + 4], fill=color)
            draw.text((x1 + 3, top + 2), text, fill=(255, 255, 255), font=font)

    return canvas


def save_comparison_grid(
    panels: Sequence[dict[str, Image.Image]],
    column_titles: Sequence[str],
    output_path: str | Path,
    dpi: int = 200,
) -> Path:
    """Save a multi-row qualitative comparison figure (e.g., GT | YOLOv11s | HematoDETR)."""
    n_rows = len(panels)
    n_cols = len(column_titles)
    if n_rows == 0 or n_cols == 0:
        raise ValueError("Both panels and column_titles must be non-empty.")

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.5 * n_cols, 4.2 * n_rows), squeeze=False)
    for row_idx, row_dict in enumerate(panels):
        for col_idx, title in enumerate(column_titles):
            ax = axes[row_idx, col_idx]
            img = row_dict[title]
            ax.imshow(img)
            ax.axis("off")
            if row_idx == 0:
                ax.set_title(title, fontsize=12, fontweight="bold", pad=8)

    plt.tight_layout(pad=0.6)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out
