"""COCO-style mAP, precision/recall/F1, per-image AP50, and Wilcoxon significance testing."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
from scipy.stats import wilcoxon
from torch.utils.data import DataLoader

from hematodetr.utils.box_ops import box_cxcywh_to_xyxy, box_iou, post_process_detections


def _compute_coco_ap_101(precisions: np.ndarray, recalls: np.ndarray) -> float:
    """Compute 101-point interpolated COCO Average Precision."""
    if precisions.size == 0 or recalls.size == 0:
        return 0.0

    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for idx in range(len(mpre) - 1, 0, -1):
        mpre[idx - 1] = max(mpre[idx - 1], mpre[idx])

    recall_thresholds = np.linspace(0.0, 1.0, 101)
    inds = np.searchsorted(mrec, recall_thresholds, side="left")
    interpolated = np.zeros_like(recall_thresholds)
    valid = inds < len(mpre)
    interpolated[valid] = mpre[inds[valid]]
    return float(np.mean(interpolated))


def _evaluate_class_at_thresholds(
    predictions: list[dict[str, torch.Tensor]],
    ground_truths: list[dict[str, torch.Tensor]],
    class_id: int,
    iou_thresholds: np.ndarray,
) -> np.ndarray:
    """Compute per-IoU-threshold 101-point AP for a single class."""
    gt_boxes_by_img: dict[int, torch.Tensor] = {}
    total_gt = 0

    for img_idx, gt in enumerate(ground_truths):
        mask = gt["labels"] == class_id
        boxes = gt["boxes"][mask].cpu()
        if boxes.numel() > 0:
            gt_boxes_by_img[img_idx] = boxes
            total_gt += len(boxes)

    if total_gt == 0:
        return np.full(len(iou_thresholds), np.nan, dtype=np.float64)

    pred_img_ids: list[int] = []
    pred_scores: list[float] = []
    pred_boxes_list: list[torch.Tensor] = []

    for img_idx, pred in enumerate(predictions):
        mask = pred["labels"] == class_id
        if not mask.any():
            continue
        boxes = pred["boxes"][mask].cpu()
        scores = pred["scores"][mask].cpu()
        for box, score in zip(boxes, scores):
            pred_img_ids.append(img_idx)
            pred_scores.append(float(score.item()))
            pred_boxes_list.append(box)

    if not pred_boxes_list:
        return np.zeros(len(iou_thresholds), dtype=np.float64)

    order = np.argsort(-np.asarray(pred_scores, dtype=np.float64), kind="mergesort")
    aps = np.zeros(len(iou_thresholds), dtype=np.float64)

    # Precompute descending IoU-ordered GT candidates per prediction for exact COCO matching.
    gt_candidates_cache: dict[int, tuple[list[int], list[float]]] = {}
    for orig_idx in order:
        img_idx = pred_img_ids[orig_idx]
        gt_boxes = gt_boxes_by_img.get(img_idx)
        if gt_boxes is None:
            gt_candidates_cache[orig_idx] = ([], [])
            continue
        ious, _ = box_iou(pred_boxes_list[orig_idx].unsqueeze(0), gt_boxes)
        sorted_ious, sorted_gt_idx = torch.sort(ious[0], descending=True)
        gt_candidates_cache[orig_idx] = (sorted_gt_idx.tolist(), sorted_ious.tolist())

    for t_idx, iou_thr in enumerate(iou_thresholds):
        matched: dict[int, np.ndarray] = {
            img_idx: np.zeros(len(boxes), dtype=bool)
            for img_idx, boxes in gt_boxes_by_img.items()
        }
        tp = np.zeros(len(order), dtype=np.float64)
        fp = np.zeros(len(order), dtype=np.float64)

        for rank_idx, orig_idx in enumerate(order):
            img_idx = pred_img_ids[orig_idx]
            gt_indices, iou_vals = gt_candidates_cache[orig_idx]
            matched_gt = False
            for gt_j, iou_val in zip(gt_indices, iou_vals):
                if iou_val < iou_thr:
                    break
                if not matched[img_idx][gt_j]:
                    matched[img_idx][gt_j] = True
                    matched_gt = True
                    break
            if matched_gt:
                tp[rank_idx] = 1.0
            else:
                fp[rank_idx] = 1.0

        cum_tp = np.cumsum(tp)
        cum_fp = np.cumsum(fp)
        recalls = cum_tp / float(total_gt)
        precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
        aps[t_idx] = _compute_coco_ap_101(precisions, recalls)

    return aps


def _compute_prf_at_threshold(
    predictions: list[dict[str, torch.Tensor]],
    ground_truths: list[dict[str, torch.Tensor]],
    num_classes: int,
    score_threshold: float = 0.5,
    iou_threshold: float = 0.5,
) -> tuple[dict[int, dict[str, float]], dict[str, float]]:
    """Compute per-class and overall Precision, Recall, and F1-Score at fixed confidence and IoU."""
    per_class: dict[int, dict[str, float]] = {}
    total_tp = 0
    total_fp = 0
    total_fn = 0

    for cls_id in range(num_classes):
        tp = 0
        fp = 0
        fn = 0

        for pred, gt in zip(predictions, ground_truths):
            gt_mask = gt["labels"] == cls_id
            gt_boxes = gt["boxes"][gt_mask].cpu()

            p_mask = (pred["labels"] == cls_id) & (pred["scores"] >= score_threshold)
            p_boxes = pred["boxes"][p_mask].cpu()
            p_scores = pred["scores"][p_mask].cpu()

            if len(p_boxes) == 0:
                fn += len(gt_boxes)
                continue
            if len(gt_boxes) == 0:
                fp += len(p_boxes)
                continue

            order = torch.argsort(p_scores, descending=True)
            p_boxes = p_boxes[order]
            ious, _ = box_iou(p_boxes, gt_boxes)

            used_gt = np.zeros(len(gt_boxes), dtype=bool)
            for row_idx in range(len(p_boxes)):
                best_iou, best_j = ious[row_idx].max(dim=0)
                j_idx = int(best_j.item())
                if float(best_iou.item()) >= iou_threshold and not used_gt[j_idx]:
                    used_gt[j_idx] = True
                    tp += 1
                else:
                    fp += 1
            fn += int((~used_gt).sum())

        prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        per_class[cls_id] = {"precision": prec, "recall": rec, "f1": f1}
        total_tp += tp
        total_fp += fp
        total_fn += fn

    overall_prec = total_tp / float(total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    overall_rec = total_tp / float(total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    overall_f1 = (
        2.0 * overall_prec * overall_rec / (overall_prec + overall_rec)
        if (overall_prec + overall_rec) > 0.0
        else 0.0
    )
    return per_class, {
        "precision": overall_prec,
        "recall": overall_rec,
        "f1": overall_f1,
    }


def evaluate_detections(
    predictions: list[dict[str, torch.Tensor]],
    ground_truths: list[dict[str, torch.Tensor]],
    class_names: Sequence[str] = ("WBC", "RBC", "Platelet"),
    score_threshold: float = 0.5,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute overall and class-wise mAP50, mAP50-95, Precision, Recall, and F1-Score."""
    iou_thresholds = np.linspace(0.50, 0.95, 10)
    num_classes = len(class_names)

    per_class_prf, overall_prf = _compute_prf_at_threshold(
        predictions=predictions,
        ground_truths=ground_truths,
        num_classes=num_classes,
        score_threshold=score_threshold,
        iou_threshold=iou_threshold,
    )

    per_class_metrics: dict[str, dict[str, float]] = {}
    map50_values: list[float] = []
    map50_95_values: list[float] = []

    for cls_id, cls_name in enumerate(class_names):
        aps = _evaluate_class_at_thresholds(predictions, ground_truths, cls_id, iou_thresholds)
        ap50 = float(aps[0]) if not np.isnan(aps[0]) else 0.0
        ap50_95 = float(np.nanmean(aps)) if not np.all(np.isnan(aps)) else 0.0
        if not np.isnan(aps[0]):
            map50_values.append(ap50)
            map50_95_values.append(ap50_95)

        per_class_metrics[cls_name] = {
            "mAP50": ap50,
            "mAP50-95": ap50_95,
            "precision": per_class_prf[cls_id]["precision"],
            "recall": per_class_prf[cls_id]["recall"],
            "f1": per_class_prf[cls_id]["f1"],
        }

    overall_map50 = float(np.mean(map50_values)) if map50_values else 0.0
    overall_map50_95 = float(np.mean(map50_95_values)) if map50_95_values else 0.0

    return {
        "overall": {
            "mAP50": overall_map50,
            "mAP50-95": overall_map50_95,
            "precision": overall_prf["precision"],
            "recall": overall_prf["recall"],
            "f1": overall_prf["f1"],
        },
        "per_class": per_class_metrics,
    }


def compute_per_image_map50(
    predictions: list[dict[str, torch.Tensor]],
    ground_truths: list[dict[str, torch.Tensor]],
    num_classes: int = 3,
    iou_threshold: float = 0.50,
) -> np.ndarray:
    """Compute per-image mAP50 vector for paired Wilcoxon signed-rank testing."""
    scores = np.zeros(len(ground_truths), dtype=np.float64)
    thr_arr = np.array([iou_threshold], dtype=np.float64)

    for idx, (pred, gt) in enumerate(zip(predictions, ground_truths)):
        cls_aps: list[float] = []
        for cls_id in range(num_classes):
            if not (gt["labels"] == cls_id).any():
                continue
            ap = _evaluate_class_at_thresholds([pred], [gt], cls_id, thr_arr)[0]
            if not np.isnan(ap):
                cls_aps.append(float(ap))
        scores[idx] = float(np.mean(cls_aps)) if cls_aps else 0.0

    return scores


def wilcoxon_signed_rank_test(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Run paired two-sided Wilcoxon signed-rank test at 95% confidence level."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Paired score vectors must share shape, got {a.shape} vs {b.shape}")

    diff = a - b
    if np.allclose(diff, 0.0):
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "alpha": alpha,
            "significant": False,
            "mean_diff": 0.0,
        }

    stat, p_val = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    return {
        "statistic": float(stat),
        "p_value": float(p_val),
        "alpha": alpha,
        "significant": bool(p_val < alpha),
        "mean_diff": float(np.mean(diff)),
    }


def _targets_to_eval_format(targets: list[dict[str, Any]]) -> list[dict[str, torch.Tensor]]:
    """Convert normalized cxcywh targets into pixel xyxy ground-truth dictionaries."""
    gt_list: list[dict[str, torch.Tensor]] = []
    for target in targets:
        orig_h, orig_w = [int(v) for v in target["orig_size"].tolist()]
        boxes = target["boxes"].cpu()
        if boxes.numel() > 0:
            boxes_xyxy = box_cxcywh_to_xyxy(boxes).clamp(0.0, 1.0)
            scale = torch.tensor([orig_w, orig_h, orig_w, orig_h], dtype=torch.float32)
            boxes_px = boxes_xyxy * scale
        else:
            boxes_px = torch.zeros((0, 4), dtype=torch.float32)
        gt_list.append(
            {
                "boxes": boxes_px,
                "labels": target["class_labels"].cpu().to(torch.long),
            }
        )
    return gt_list


@torch.no_grad()
def collect_detr_predictions(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    ap_score_threshold: float = 0.001,
    max_detections: int = 300,
) -> tuple[list[dict[str, torch.Tensor]], list[dict[str, torch.Tensor]]]:
    """Run inference over a dataloader for DETR-family models and gather pixel-space outputs."""
    model.eval()
    predictions: list[dict[str, torch.Tensor]] = []
    ground_truths: list[dict[str, torch.Tensor]] = []

    for batch in dataloader:
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        pixel_mask = batch["pixel_mask"].to(device, non_blocking=True)
        targets = batch["labels"]

        outputs = model(pixel_values=pixel_values, pixel_mask=pixel_mask)
        target_sizes = torch.stack([t["orig_size"] for t in targets]).to(device)
        decoded = post_process_detections(
            logits=outputs["logits"],
            pred_boxes=outputs["pred_boxes"],
            target_sizes=target_sizes,
            score_mode=outputs.get("score_mode", "softmax"),
            score_threshold=ap_score_threshold,
            max_detections=max_detections,
        )

        for item in decoded:
            predictions.append(
                {
                    "boxes": item["boxes"].cpu(),
                    "scores": item["scores"].cpu(),
                    "labels": item["labels"].cpu(),
                }
            )
        ground_truths.extend(_targets_to_eval_format(targets))

    return predictions, ground_truths


@torch.no_grad()
def collect_faster_rcnn_predictions(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    input_size: int = 1024,
    ap_score_threshold: float = 0.001,
) -> tuple[list[dict[str, torch.Tensor]], list[dict[str, torch.Tensor]]]:
    """Run inference over a dataloader for Faster R-CNN and map outputs back to original size."""
    model.eval()
    predictions: list[dict[str, torch.Tensor]] = []
    ground_truths: list[dict[str, torch.Tensor]] = []

    for images, targets in dataloader:
        gpu_images = [img.to(device, non_blocking=True) for img in images]
        orig_sizes = [(int(t["orig_size"][0]), int(t["orig_size"][1])) for t in targets]
        decoded = model.predict(
            gpu_images,
            orig_sizes=orig_sizes,
            input_size=input_size,
            score_threshold=ap_score_threshold,
        )
        for item, t in zip(decoded, targets):
            predictions.append(
                {
                    "boxes": item["boxes"].cpu(),
                    "scores": item["scores"].cpu(),
                    "labels": item["labels"].cpu(),
                }
            )
            orig_h, orig_w = [int(v) for v in t["orig_size"].tolist()]
            gt_boxes = t["boxes"].cpu().clone()
            if gt_boxes.numel() > 0:
                gt_boxes[:, 0::2] = gt_boxes[:, 0::2] * (float(orig_w) / float(input_size))
                gt_boxes[:, 1::2] = gt_boxes[:, 1::2] * (float(orig_h) / float(input_size))
            ground_truths.append(
                {
                    "boxes": gt_boxes,
                    "labels": (t["labels"].cpu() - 1).clamp(min=0),
                }
            )

    return predictions, ground_truths
