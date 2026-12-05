"""Utility helpers for bounding boxes, reproducibility, and qualitative plotting."""

from hematodetr.utils.box_ops import (
    box_area,
    box_cxcywh_to_xyxy,
    box_iou,
    box_xyxy_to_cxcywh,
    generalized_box_iou,
    post_process_detections,
)
from hematodetr.utils.seed import seed_everything
from hematodetr.utils.visualization import draw_detections_on_image, save_comparison_grid

__all__ = [
    "box_area",
    "box_cxcywh_to_xyxy",
    "box_iou",
    "box_xyxy_to_cxcywh",
    "generalized_box_iou",
    "post_process_detections",
    "seed_everything",
    "draw_detections_on_image",
    "save_comparison_grid",
]
