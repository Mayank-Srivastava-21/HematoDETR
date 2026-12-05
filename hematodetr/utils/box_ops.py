"""Bounding box coordinate transforms, IoU/GIoU, and NMS-free post-processing."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """Convert boxes from (cx, cy, w, h) to (x1, y1, x2, y2)."""
    cx, cy, w, h = boxes.unbind(-1)
    half_w = 0.5 * w
    half_h = 0.5 * h
    return torch.stack((cx - half_w, cy - half_h, cx + half_w, cy + half_h), dim=-1)


def box_xyxy_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
    """Convert boxes from (x1, y1, x2, y2) to (cx, cy, w, h)."""
    x1, y1, x2, y2 = boxes.unbind(-1)
    return torch.stack((0.5 * (x1 + x2), 0.5 * (y1 + y2), x2 - x1, y2 - y1), dim=-1)


def box_area(boxes: torch.Tensor) -> torch.Tensor:
    """Compute area of (x1, y1, x2, y2) boxes, clamping degenerate edges at zero."""
    return (boxes[..., 2] - boxes[..., 0]).clamp(min=0) * (
        boxes[..., 3] - boxes[..., 1]
    ).clamp(min=0)


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute pairwise IoU and union between two (N, 4) and (M, 4) xyxy box tensors."""
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        empty = torch.zeros((boxes1.shape[0], boxes2.shape[0]), dtype=boxes1.dtype, device=boxes1.device)
        return empty, empty

    area1 = box_area(boxes1)
    area2 = box_area(boxes2)

    lt = torch.max(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[None, :, 2:])

    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2[None, :] - inter
    iou = inter / union.clamp(min=1e-7)
    return iou, union


def generalized_box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """Compute pairwise Generalized IoU (GIoU) for two sets of xyxy boxes."""
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return torch.zeros((boxes1.shape[0], boxes2.shape[0]), dtype=boxes1.dtype, device=boxes1.device)

    # Guard against inverted edges produced early in training before coordinates stabilize.
    b1 = torch.cat([torch.min(boxes1[:, :2], boxes1[:, 2:]), torch.max(boxes1[:, :2], boxes1[:, 2:])], dim=-1)
    b2 = torch.cat([torch.min(boxes2[:, :2], boxes2[:, 2:]), torch.max(boxes2[:, :2], boxes2[:, 2:])], dim=-1)

    iou, union = box_iou(b1, b2)

    lt = torch.min(b1[:, None, :2], b2[None, :, :2])
    rb = torch.max(b1[:, None, 2:], b2[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    enclosing_area = (wh[:, :, 0] * wh[:, :, 1]).clamp(min=1e-7)

    return iou - (enclosing_area - union) / enclosing_area


@torch.no_grad()
def post_process_detections(
    logits: torch.Tensor,
    pred_boxes: torch.Tensor,
    target_sizes: torch.Tensor,
    score_mode: str = "softmax",
    score_threshold: float = 0.05,
    max_detections: int = 300,
) -> list[dict[str, torch.Tensor]]:
    """Decode DETR predictions into pixel-space detections without NMS.

    Args:
        logits: Classification logits of shape (B, Q, C + 1) for softmax or (B, Q, C) for sigmoid.
        pred_boxes: Normalized boxes in (cx, cy, w, h) format of shape (B, Q, 4).
        target_sizes: Tensor of shape (B, 2) containing original (height, width) per image.
        score_mode: Either "softmax" (HematoDETR / DETR) or "sigmoid" (Deformable DETR).
        score_threshold: Minimum confidence score to keep.
        max_detections: Maximum detections returned per image.
    """
    if len(logits) != len(target_sizes):
        raise ValueError("Batch size mismatch between logits and target_sizes.")

    boxes_xyxy = box_cxcywh_to_xyxy(pred_boxes).clamp(min=0.0, max=1.0)
    img_h, img_w = target_sizes.unbind(1)
    scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1).to(boxes_xyxy.dtype)
    boxes_xyxy = boxes_xyxy * scale_fct[:, None, :]

    results: list[dict[str, torch.Tensor]] = []

    if score_mode == "softmax":
        probs = F.softmax(logits, dim=-1)
        # Drop the final background/no-object logit as specified in Section 3.2.
        scores, labels = probs[..., :-1].max(dim=-1)
        for s, l, b in zip(scores, labels, boxes_xyxy):
            keep = s >= score_threshold
            s, l, b = s[keep], l[keep], b[keep]
            if s.numel() > max_detections:
                order = torch.argsort(s, descending=True)[:max_detections]
                s, l, b = s[order], l[order], b[order]
            results.append({"scores": s, "labels": l, "boxes": b})
    elif score_mode == "sigmoid":
        probs = logits.sigmoid()
        num_queries, num_classes = probs.shape[1], probs.shape[2]
        topk_k = min(max_detections, num_queries * num_classes)
        flat_probs = probs.view(probs.shape[0], -1)
        topk_scores, topk_indices = torch.topk(flat_probs, k=topk_k, dim=1)
        topk_boxes_idx = topk_indices // num_classes
        topk_labels = topk_indices % num_classes
        for s, l, idx, b in zip(topk_scores, topk_labels, topk_boxes_idx, boxes_xyxy):
            keep = s >= score_threshold
            results.append({"scores": s[keep], "labels": l[keep], "boxes": b[idx[keep]]})
    else:
        raise ValueError(f"Unsupported score_mode: {score_mode!r}")

    return results
