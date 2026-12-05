"""Model definitions, backbones, custom losses, and baseline wrappers."""

from hematodetr.models.backbones import TimmConvEncoder, resolve_timm_backbone_id
from hematodetr.models.baselines import (
    FasterRCNNWrapper,
    RFDETRRunner,
    YOLOv11sRunner,
    build_faster_rcnn,
)
from hematodetr.models.hematodetr import (
    DeformableDETR,
    HematoDETR,
    VanillaDETR,
    build_detr_family_model,
)
from hematodetr.models.losses import HematoDetrCriterion, HungarianMatcher

__all__ = [
    "TimmConvEncoder",
    "resolve_timm_backbone_id",
    "HematoDETR",
    "VanillaDETR",
    "DeformableDETR",
    "build_detr_family_model",
    "HungarianMatcher",
    "HematoDetrCriterion",
    "FasterRCNNWrapper",
    "build_faster_rcnn",
    "YOLOv11sRunner",
    "RFDETRRunner",
]
