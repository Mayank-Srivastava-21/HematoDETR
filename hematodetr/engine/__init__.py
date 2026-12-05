"""Training and COCO-style evaluation engines for HematoDETR and baseline models."""

from hematodetr.engine.evaluator import (
    collect_detr_predictions,
    collect_faster_rcnn_predictions,
    compute_per_image_map50,
    evaluate_detections,
    wilcoxon_signed_rank_test,
)
from hematodetr.engine.trainer import Trainer

__all__ = [
    "Trainer",
    "collect_detr_predictions",
    "collect_faster_rcnn_predictions",
    "compute_per_image_map50",
    "evaluate_detections",
    "wilcoxon_signed_rank_test",
]
