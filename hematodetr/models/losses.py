"""Hungarian bipartite matcher and dynamically class-weighted loss (Eqs. 1 and 2)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from hematodetr.utils.box_ops import box_cxcywh_to_xyxy, generalized_box_iou


class HungarianMatcher(nn.Module):
    """Optimal one-to-one bipartite assignment between predicted queries and ground-truth cells."""

    def __init__(
        self,
        cost_class: float = 1.0,
        cost_bbox: float = 5.0,
        cost_giou: float = 2.0,
        score_mode: str = "softmax",
    ) -> None:
        super().__init__()
        self.cost_class = float(cost_class)
        self.cost_bbox = float(cost_bbox)
        self.cost_giou = float(cost_giou)
        self.score_mode = score_mode

    @torch.no_grad()
    def forward(
        self,
        pred_logits: torch.Tensor,
        pred_boxes: torch.Tensor,
        targets: list[dict[str, Any]],
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        bsz, num_queries = pred_logits.shape[:2]

        if self.score_mode == "softmax":
            out_prob = pred_logits.float().flatten(0, 1).softmax(-1)
        else:
            out_prob = pred_logits.float().flatten(0, 1).sigmoid()

        out_bbox = pred_boxes.float().flatten(0, 1)

        tgt_ids_list = [t["class_labels"].to(pred_logits.device) for t in targets]
        tgt_bbox_list = [t["boxes"].float().to(pred_boxes.device) for t in targets]

        if sum(len(b) for b in tgt_bbox_list) == 0:
            empty = torch.empty(0, dtype=torch.int64)
            return [(empty, empty) for _ in range(bsz)]

        tgt_ids = torch.cat(tgt_ids_list)
        tgt_bbox = torch.cat(tgt_bbox_list)

        cost_class = -out_prob[:, tgt_ids]
        cost_bbox = torch.cdist(out_bbox, tgt_bbox, p=1)
        cost_giou = -generalized_box_iou(
            box_cxcywh_to_xyxy(out_bbox),
            box_cxcywh_to_xyxy(tgt_bbox),
        )

        cost_matrix = (
            self.cost_class * cost_class
            + self.cost_bbox * cost_bbox
            + self.cost_giou * cost_giou
        )
        cost_matrix = cost_matrix.view(bsz, num_queries, -1).cpu()
        # Guard against non-finite entries early in AMP training before SciPy assignment.
        cost_matrix = torch.nan_to_num(cost_matrix, nan=1e6, posinf=1e6, neginf=-1e6)

        sizes = [len(t["boxes"]) for t in targets]
        indices = [
            linear_sum_assignment(c[i].numpy())
            for i, c in enumerate(cost_matrix.split(sizes, dim=-1))
        ]
        return [
            (
                torch.as_tensor(src_idx, dtype=torch.int64),
                torch.as_tensor(tgt_idx, dtype=torch.int64),
            )
            for src_idx, tgt_idx in indices
        ]


class HematoDetrCriterion(nn.Module):
    """Dynamically class-weighted cross-entropy + L1 box loss across final and auxiliary layers."""

    def __init__(
        self,
        num_classes: int = 3,
        matcher: HungarianMatcher | None = None,
        class_counts: torch.Tensor | None = None,
        use_dynamic_weights: bool = True,
        epsilon: float = 1e-6,
        eos_coef: float = 0.1,
        cls_loss_coef: float = 1.0,
        bbox_loss_coef: float = 5.0,
        giou_loss_coef: float = 0.0,
        aux_loss_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.matcher = matcher if matcher is not None else HungarianMatcher()
        self.use_dynamic_weights = bool(use_dynamic_weights)
        self.epsilon = float(epsilon)
        self.eos_coef = float(eos_coef)
        self.cls_loss_coef = float(cls_loss_coef)
        self.bbox_loss_coef = float(bbox_loss_coef)
        self.giou_loss_coef = float(giou_loss_coef)
        self.aux_loss_weight = float(aux_loss_weight)

        if self.use_dynamic_weights and class_counts is not None:
            if len(class_counts) != self.num_classes + 1:
                raise ValueError(
                    f"Expected {self.num_classes + 1} class counts (including background), "
                    f"got {len(class_counts)}."
                )
            # Eq. (1): w_c = 1 / (n_c + eps). Scale-normalized for float32/AMP numerical stability
            # while keeping exact inverse-frequency ratios across WBC, RBC, Platelet, and background.
            raw_weights = 1.0 / (class_counts.to(torch.float32) + self.epsilon)
            norm_weights = raw_weights / raw_weights.mean().clamp(min=1e-12)
        else:
            raw_weights = torch.ones(self.num_classes + 1, dtype=torch.float32)
            raw_weights[-1] = self.eos_coef
            norm_weights = raw_weights.clone()

        self.register_buffer("raw_class_weights", raw_weights)
        self.register_buffer("class_weights", norm_weights)

    @staticmethod
    def _get_src_permutation_idx(
        indices: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _loss_labels(
        self,
        pred_logits: torch.Tensor,
        targets: list[dict[str, Any]],
        indices: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat(
            [t["class_labels"][tgt_idx] for t, (_, tgt_idx) in zip(targets, indices)]
        ).to(pred_logits.device)

        target_classes = torch.full(
            pred_logits.shape[:2],
            self.num_classes,
            dtype=torch.long,
            device=pred_logits.device,
        )
        if idx[0].numel() > 0:
            target_classes[idx] = target_classes_o

        # Compute cross-entropy in float32 to prevent weight underflow under AMP autocast.
        return F.cross_entropy(
            pred_logits.float().transpose(1, 2),
            target_classes,
            weight=self.class_weights.to(device=pred_logits.device, dtype=torch.float32),
        )

    def _loss_boxes(
        self,
        pred_boxes: torch.Tensor,
        targets: list[dict[str, Any]],
        indices: list[tuple[torch.Tensor, torch.Tensor]],
        num_boxes: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        idx = self._get_src_permutation_idx(indices)
        if idx[0].numel() == 0:
            zero = pred_boxes.sum() * 0.0
            return zero, zero

        src_boxes = pred_boxes[idx].float()
        target_boxes = torch.cat(
            [t["boxes"][tgt_idx] for t, (_, tgt_idx) in zip(targets, indices)],
            dim=0,
        ).to(device=pred_boxes.device, dtype=torch.float32)

        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction="none").sum() / num_boxes

        loss_giou = pred_boxes.sum() * 0.0
        if self.giou_loss_coef > 0.0:
            giou = torch.diag(
                generalized_box_iou(
                    box_cxcywh_to_xyxy(src_boxes),
                    box_cxcywh_to_xyxy(target_boxes),
                )
            )
            loss_giou = (1.0 - giou).sum() / num_boxes

        return loss_bbox, loss_giou

    def _compute_single_layer_loss(
        self,
        pred_logits: torch.Tensor,
        pred_boxes: torch.Tensor,
        targets: list[dict[str, Any]],
        num_boxes: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        indices = self.matcher(pred_logits, pred_boxes, targets)
        loss_cls = self._loss_labels(pred_logits, targets, indices)
        loss_bbox, loss_giou = self._loss_boxes(pred_boxes, targets, indices, num_boxes)
        return loss_cls, loss_bbox, loss_giou

    def forward(
        self,
        outputs: dict[str, Any],
        targets: list[dict[str, Any]],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        num_boxes = float(max(sum(len(t["boxes"]) for t in targets), 1))

        loss_cls, loss_bbox, loss_giou = self._compute_single_layer_loss(
            outputs["logits"],
            outputs["pred_boxes"],
            targets,
            num_boxes,
        )
        total_loss = (
            self.cls_loss_coef * loss_cls
            + self.bbox_loss_coef * loss_bbox
            + self.giou_loss_coef * loss_giou
        )

        metrics: dict[str, float] = {
            "loss_cls": float(loss_cls.detach().item()),
            "loss_bbox": float(loss_bbox.detach().item()),
        }
        if self.giou_loss_coef > 0.0:
            metrics["loss_giou"] = float(loss_giou.detach().item())

        aux_outputs = outputs.get("aux_outputs") or []
        if aux_outputs and self.aux_loss_weight > 0.0:
            aux_total = total_loss.new_zeros(())
            for aux in aux_outputs:
                a_cls, a_bbox, a_giou = self._compute_single_layer_loss(
                    aux["logits"],
                    aux["pred_boxes"],
                    targets,
                    num_boxes,
                )
                aux_total = aux_total + (
                    self.cls_loss_coef * a_cls
                    + self.bbox_loss_coef * a_bbox
                    + self.giou_loss_coef * a_giou
                )
            total_loss = total_loss + self.aux_loss_weight * aux_total
            metrics["loss_aux"] = float((self.aux_loss_weight * aux_total).detach().item())

        metrics["loss_total"] = float(total_loss.detach().item())
        return total_loss, metrics
