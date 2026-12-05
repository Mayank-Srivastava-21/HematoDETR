"""HematoDETR (RT-DETR + HGNetv2-L) and competing DETR-family architectures (Table 1)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from transformers import (
    DeformableDetrForObjectDetection,
    DetrForObjectDetection,
    RTDetrForObjectDetection,
)

from hematodetr.models.backbones import TimmConvEncoder


def _replace_conv_backbone(model: nn.Module, new_backbone: TimmConvEncoder) -> None:
    """Attach a TimmConvEncoder whether transformers wraps it in ConvModel or directly."""
    if hasattr(model.backbone, "conv_encoder"):
        model.backbone.conv_encoder = new_backbone
    else:
        model.backbone = new_backbone


def _split_backbone_and_head_params(
    model: nn.Module,
    backbone_module: nn.Module,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float,
) -> list[dict[str, Any]]:
    """Build AdamW parameter groups with differential LRs (Section 3.2)."""
    backbone_param_ids = {id(p) for p in backbone_module.parameters()}
    backbone_params = [p for p in model.parameters() if p.requires_grad and id(p) in backbone_param_ids]
    head_params = [p for p in model.parameters() if p.requires_grad and id(p) not in backbone_param_ids]

    groups: list[dict[str, Any]] = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": backbone_lr, "weight_decay": weight_decay})
    if head_params:
        groups.append({"params": head_params, "lr": head_lr, "weight_decay": weight_decay})
    return groups


class HematoDETR(nn.Module):
    """RT-DETR enhanced with HGNetv2-L backbone and softmax cell-classification head."""

    score_mode = "softmax"

    def __init__(
        self,
        num_classes: int = 3,
        backbone: str = "hgnetv2_l",
        pretrained_rtdetr: str = "PekingU/rtdetr_r50vd",
        pretrained_backbone: bool = True,
        freeze_backbone_batch_norms: bool = False,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.backbone_name = backbone

        # RTDetrForObjectDetection sizes class_embed directly to config.num_labels,
        # so we pass num_classes + 1 to reserve the final logit for background (no-object).
        self.rtdetr = RTDetrForObjectDetection.from_pretrained(
            pretrained_rtdetr,
            num_labels=self.num_classes + 1,
            ignore_mismatched_sizes=True,
        )

        if backbone.lower() != "native":
            conv_encoder = TimmConvEncoder(
                backbone_name=backbone,
                num_stages=3,
                pretrained=pretrained_backbone,
                freeze_batch_norms=freeze_backbone_batch_norms,
            )
            _replace_conv_backbone(self.rtdetr.model, conv_encoder)

            hidden_dim = self.rtdetr.config.encoder_hidden_dim
            new_channels = conv_encoder.intermediate_channel_sizes
            if len(new_channels) != len(self.rtdetr.model.encoder_input_proj):
                raise ValueError(
                    f"Backbone produced {len(new_channels)} levels, expected "
                    f"{len(self.rtdetr.model.encoder_input_proj)}."
                )

            for idx, in_ch in enumerate(new_channels):
                existing_in_ch = self.rtdetr.model.encoder_input_proj[idx][0].in_channels
                if existing_in_ch != in_ch:
                    self.rtdetr.model.encoder_input_proj[idx] = nn.Sequential(
                        nn.Conv2d(in_ch, hidden_dim, kernel_size=1, bias=False),
                        nn.BatchNorm2d(hidden_dim),
                    )
            self.rtdetr.config.encoder_in_channels = list(new_channels)

    def forward(
        self,
        pixel_values: torch.Tensor,
        pixel_mask: torch.Tensor | None = None,
        labels: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        del labels  # Loss is computed externally by HematoDetrCriterion.
        if pixel_mask is None:
            pixel_mask = torch.ones(
                pixel_values.shape[0],
                pixel_values.shape[2],
                pixel_values.shape[3],
                dtype=torch.bool,
                device=pixel_values.device,
            )

        outputs = self.rtdetr.model(pixel_values=pixel_values, pixel_mask=pixel_mask)

        inter_logits = outputs.intermediate_logits
        inter_boxes = outputs.intermediate_reference_points
        if isinstance(inter_logits, (tuple, list)):
            inter_logits = torch.stack(inter_logits, dim=1)
        if isinstance(inter_boxes, (tuple, list)):
            inter_boxes = torch.stack(inter_boxes, dim=1)

        aux_outputs = [
            {
                "logits": inter_logits[:, layer_idx],
                "pred_boxes": inter_boxes[:, layer_idx],
            }
            for layer_idx in range(inter_logits.shape[1] - 1)
        ]

        return {
            "logits": inter_logits[:, -1],
            "pred_boxes": inter_boxes[:, -1],
            "aux_outputs": aux_outputs,
            "score_mode": self.score_mode,
        }

    def get_param_groups(
        self,
        backbone_lr: float = 1e-5,
        head_lr: float = 1e-4,
        weight_decay: float = 1e-4,
    ) -> list[dict[str, Any]]:
        return _split_backbone_and_head_params(
            self,
            self.rtdetr.model.backbone,
            backbone_lr=backbone_lr,
            head_lr=head_lr,
            weight_decay=weight_decay,
        )


class VanillaDETR(nn.Module):
    """Vanilla DETR baseline supporting ResNet-50, ResNet-101, HGNetv2-B, and HGNetv2-L."""

    score_mode = "softmax"

    def __init__(
        self,
        num_classes: int = 3,
        backbone: str = "resnet50",
        pretrained_detr: str = "facebook/detr-resnet-50",
        pretrained_backbone: bool = True,
        freeze_backbone_batch_norms: bool = False,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.backbone_name = backbone

        # DetrForObjectDetection internally sizes class_labels_classifier to num_labels + 1.
        self.detr = DetrForObjectDetection.from_pretrained(
            pretrained_detr,
            num_labels=self.num_classes,
            ignore_mismatched_sizes=True,
        )

        if backbone.lower() != "native":
            conv_encoder = TimmConvEncoder(
                backbone_name=backbone,
                num_stages=1,
                pretrained=pretrained_backbone,
                freeze_batch_norms=freeze_backbone_batch_norms,
            )
            _replace_conv_backbone(self.detr.model, conv_encoder)
            in_ch = conv_encoder.intermediate_channel_sizes[-1]
            if self.detr.model.input_projection.in_channels != in_ch:
                self.detr.model.input_projection = nn.Conv2d(
                    in_ch,
                    self.detr.config.d_model,
                    kernel_size=1,
                )

    def forward(
        self,
        pixel_values: torch.Tensor,
        pixel_mask: torch.Tensor | None = None,
        labels: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        del labels
        if pixel_mask is None:
            pixel_mask = torch.ones(
                pixel_values.shape[0],
                pixel_values.shape[2],
                pixel_values.shape[3],
                dtype=torch.bool,
                device=pixel_values.device,
            )

        outputs = self.detr.model(pixel_values=pixel_values, pixel_mask=pixel_mask)
        logits = self.detr.class_labels_classifier(outputs.last_hidden_state)
        pred_boxes = self.detr.bbox_predictor(outputs.last_hidden_state).sigmoid()

        aux_outputs: list[dict[str, torch.Tensor]] = []
        if outputs.intermediate_hidden_states is not None:
            inter = outputs.intermediate_hidden_states
            # DetrModel returns (B, decoder_layers, Q, D) or (decoder_layers, B, Q, D).
            if inter.shape[0] != pixel_values.shape[0] and inter.shape[1] == pixel_values.shape[0]:
                inter = inter.permute(1, 0, 2, 3)
            for layer_idx in range(inter.shape[1] - 1):
                hidden = inter[:, layer_idx]
                aux_outputs.append(
                    {
                        "logits": self.detr.class_labels_classifier(hidden),
                        "pred_boxes": self.detr.bbox_predictor(hidden).sigmoid(),
                    }
                )

        return {
            "logits": logits,
            "pred_boxes": pred_boxes,
            "aux_outputs": aux_outputs,
            "score_mode": self.score_mode,
        }

    def get_param_groups(
        self,
        backbone_lr: float = 1e-5,
        head_lr: float = 1e-4,
        weight_decay: float = 1e-4,
    ) -> list[dict[str, Any]]:
        return _split_backbone_and_head_params(
            self,
            self.detr.model.backbone,
            backbone_lr=backbone_lr,
            head_lr=head_lr,
            weight_decay=weight_decay,
        )


class DeformableDETR(nn.Module):
    """Deformable DETR baseline supporting ResNet-50, ResNet-101, HGNetv2-B, and HGNetv2-L."""

    score_mode = "sigmoid"

    def __init__(
        self,
        num_classes: int = 3,
        backbone: str = "resnet50",
        pretrained_detr: str = "SenseTime/deformable-detr",
        pretrained_backbone: bool = True,
        freeze_backbone_batch_norms: bool = False,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.backbone_name = backbone

        self.deformable_detr = DeformableDetrForObjectDetection.from_pretrained(
            pretrained_detr,
            num_labels=self.num_classes,
            ignore_mismatched_sizes=True,
        )

        if backbone.lower() != "native":
            conv_encoder = TimmConvEncoder(
                backbone_name=backbone,
                num_stages=3,
                pretrained=pretrained_backbone,
                freeze_batch_norms=freeze_backbone_batch_norms,
            )
            _replace_conv_backbone(self.deformable_detr.model, conv_encoder)

            d_model = self.deformable_detr.config.d_model
            num_levels = self.deformable_detr.config.num_feature_levels
            in_channels = conv_encoder.intermediate_channel_sizes
            proj_list = []
            for ch in in_channels:
                proj_list.append(
                    nn.Sequential(
                        nn.Conv2d(ch, d_model, kernel_size=1),
                        nn.GroupNorm(32, d_model),
                    )
                )
            prev_ch = in_channels[-1]
            for _ in range(max(0, num_levels - len(in_channels))):
                proj_list.append(
                    nn.Sequential(
                        nn.Conv2d(prev_ch, d_model, kernel_size=3, stride=2, padding=1),
                        nn.GroupNorm(32, d_model),
                    )
                )
                prev_ch = d_model

            if len(proj_list) == len(self.deformable_detr.model.input_proj):
                for idx, new_proj in enumerate(proj_list):
                    old_in = self.deformable_detr.model.input_proj[idx][0].in_channels
                    if old_in != new_proj[0].in_channels:
                        self.deformable_detr.model.input_proj[idx] = new_proj
            else:
                self.deformable_detr.model.input_proj = nn.ModuleList(proj_list)

    def forward(
        self,
        pixel_values: torch.Tensor,
        pixel_mask: torch.Tensor | None = None,
        labels: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        hf_labels = None
        if labels is not None:
            hf_labels = [
                {
                    "class_labels": t["class_labels"].to(pixel_values.device),
                    "boxes": t["boxes"].to(pixel_values.device),
                }
                for t in labels
            ]

        outputs = self.deformable_detr(
            pixel_values=pixel_values,
            pixel_mask=pixel_mask,
            labels=hf_labels,
        )
        return {
            "logits": outputs.logits,
            "pred_boxes": outputs.pred_boxes,
            "aux_outputs": outputs.auxiliary_outputs or [],
            "loss": outputs.loss,
            "loss_dict": outputs.loss_dict,
            "score_mode": self.score_mode,
        }

    def get_param_groups(
        self,
        backbone_lr: float = 1e-5,
        head_lr: float = 1e-4,
        weight_decay: float = 1e-4,
    ) -> list[dict[str, Any]]:
        return _split_backbone_and_head_params(
            self,
            self.deformable_detr.model.backbone,
            backbone_lr=backbone_lr,
            head_lr=head_lr,
            weight_decay=weight_decay,
        )


def build_detr_family_model(
    architecture: str,
    backbone: str,
    num_classes: int = 3,
    pretrained_checkpoint: str | None = None,
    pretrained_backbone: bool = True,
    freeze_backbone_batch_norms: bool = False,
) -> nn.Module:
    """Factory for HematoDETR (RT-DETR), Vanilla DETR, and Deformable DETR."""
    arch = architecture.strip().lower().replace("-", "_")
    if arch in ("rt_detr", "rtdetr", "hematodetr"):
        ckpt = pretrained_checkpoint or "PekingU/rtdetr_r50vd"
        return HematoDETR(
            num_classes=num_classes,
            backbone=backbone,
            pretrained_rtdetr=ckpt,
            pretrained_backbone=pretrained_backbone,
            freeze_backbone_batch_norms=freeze_backbone_batch_norms,
        )
    if arch == "detr":
        default_ckpt = "facebook/detr-resnet-101" if backbone == "resnet101" else "facebook/detr-resnet-50"
        return VanillaDETR(
            num_classes=num_classes,
            backbone=backbone,
            pretrained_detr=pretrained_checkpoint or default_ckpt,
            pretrained_backbone=pretrained_backbone,
            freeze_backbone_batch_norms=freeze_backbone_batch_norms,
        )
    if arch in ("deformable_detr", "deformable"):
        return DeformableDETR(
            num_classes=num_classes,
            backbone=backbone,
            pretrained_detr=pretrained_checkpoint or "SenseTime/deformable-detr",
            pretrained_backbone=pretrained_backbone,
            freeze_backbone_batch_norms=freeze_backbone_batch_norms,
        )
    raise ValueError(f"Unsupported DETR architecture: {architecture!r}")
