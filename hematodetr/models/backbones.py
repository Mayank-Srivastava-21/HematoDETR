"""CNN backbone wrappers compatible with Hugging Face DETR, Deformable DETR, and RT-DETR."""

from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

BACKBONE_CANDIDATES: dict[str, tuple[str, ...]] = {
    "resnet50": ("resnet50.a1_in1k", "resnet50"),
    "resnet101": ("resnet101.a1_in1k", "resnet101"),
    "hgnetv2_b": (
        "hgnetv2_b2.ssld_stage1_in22k_in1k",
        "hgnetv2_b3.ssld_stage1_in22k_in1k",
        "hgnetv2_b2",
        "hgnetv2_b3",
    ),
    "hgnetv2_l": (
        "hgnetv2_b5.ssld_stage2_ft_in1k",
        "hgnetv2_b4.ssld_stage1_in22k_in1k",
        "hgnetv2_b5",
        "hgnetv2_b4",
    ),
}


def resolve_timm_backbone_id(backbone_name: str) -> str:
    """Resolve paper backbone aliases (e.g. hgnetv2_l) to an available timm model ID."""
    key = backbone_name.strip().lower().replace("-", "_")
    candidates = BACKBONE_CANDIDATES.get(key, (backbone_name,))
    for candidate in candidates:
        if timm.list_models(candidate):
            return candidate
        base = candidate.split(".")[0]
        matches = timm.list_models(f"{base}*")
        if matches:
            return matches[0]
    raise ValueError(
        f"Could not find a timm backbone matching {backbone_name!r}. "
        "Ensure timm>=1.0.8 is installed or pass a valid timm model identifier."
    )


def _select_stage_indices(reductions: list[int], num_stages: int) -> tuple[int, ...]:
    """Pick backbone stage indices matching strides [8, 16, 32] (or deepest C5 for num_stages=1)."""
    n = len(reductions)
    if num_stages == 1:
        return (n - 1,)

    if num_stages == 3:
        target_strides = (8, 16, 32)
        matched = [idx for idx, r in enumerate(reductions) if r in target_strides]
        if len(matched) == 3:
            return tuple(matched)

    if n < num_stages:
        raise ValueError(f"Backbone exposes only {n} stages, cannot select {num_stages}.")
    return tuple(range(n - num_stages, n))


class _FrozenBatchNorm2d(nn.Module):
    """BatchNorm2d with fixed affine stats to stabilize fine-tuning on small batches."""

    def __init__(self, num_features: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.register_buffer("weight", torch.ones(num_features))
        self.register_buffer("bias", torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.reshape(1, -1, 1, 1)
        b = self.bias.reshape(1, -1, 1, 1)
        rm = self.running_mean.reshape(1, -1, 1, 1)
        rv = self.running_var.reshape(1, -1, 1, 1)
        scale = w * (rv + self.eps).rsqrt()
        shift = b - rm * scale
        return x * scale + shift


def _freeze_batch_norms(module: nn.Module) -> None:
    """Recursively replace nn.BatchNorm2d layers with _FrozenBatchNorm2d."""
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            frozen = _FrozenBatchNorm2d(child.num_features, eps=child.eps)
            with torch.no_grad():
                frozen.weight.copy_(child.weight)
                frozen.bias.copy_(child.bias)
                frozen.running_mean.copy_(child.running_mean)
                frozen.running_var.copy_(child.running_var)
            setattr(module, name, frozen)
        else:
            _freeze_batch_norms(child)


class TimmConvEncoder(nn.Module):
    """Adapter exposing a timm feature extractor with Hugging Face ConvEncoder semantics."""

    def __init__(
        self,
        backbone_name: str,
        num_stages: int = 3,
        pretrained: bool = True,
        freeze_batch_norms: bool = False,
    ) -> None:
        super().__init__()
        self.model_id = resolve_timm_backbone_id(backbone_name)

        probe = timm.create_model(self.model_id, features_only=True, pretrained=False)
        reductions = list(probe.feature_info.reduction())
        del probe

        out_indices = _select_stage_indices(reductions, num_stages=num_stages)
        self.backbone = timm.create_model(
            self.model_id,
            features_only=True,
            out_indices=out_indices,
            pretrained=pretrained,
        )
        if freeze_batch_norms:
            _freeze_batch_norms(self.backbone)

        self.intermediate_channel_sizes: list[int] = list(self.backbone.feature_info.channels())
        self.strides: list[int] = list(self.backbone.feature_info.reduction())

    def forward(
        self,
        pixel_values: torch.Tensor,
        pixel_mask: torch.Tensor,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        features = self.backbone(pixel_values)
        outputs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for feat in features:
            mask = F.interpolate(
                pixel_mask[None].float(),
                size=feat.shape[-2:],
                mode="nearest",
            ).to(torch.bool)[0]
            outputs.append((feat, mask))
        return outputs
