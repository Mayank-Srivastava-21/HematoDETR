"""Training loop implementing differential LR, cosine warmup, AMP, and early stopping."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup

from hematodetr.engine.evaluator import (
    collect_detr_predictions,
    collect_faster_rcnn_predictions,
    evaluate_detections,
)


class Trainer:
    """Unified trainer for HematoDETR, DETR variants, and Faster R-CNN baselines."""

    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module | None,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
        output_dir: str | Path,
        class_names: Sequence[str] = ("WBC", "RBC", "Platelet"),
        epochs: int = 100,
        grad_accum_steps: int = 1,
        backbone_lr: float = 1e-5,
        head_lr: float = 1e-4,
        weight_decay: float = 1e-4,
        warmup_steps: int = 200,
        grad_clip_norm: float = 0.1,
        amp: bool = True,
        early_stopping_patience: int = 15,
        eval_score_threshold: float = 0.5,
        eval_iou_threshold: float = 0.5,
        image_size: int = 1024,
        is_faster_rcnn: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.model = model.to(device)
        self.criterion = criterion.to(device) if criterion is not None else None
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.class_names = tuple(class_names)

        self.epochs = int(epochs)
        self.grad_accum_steps = max(1, int(grad_accum_steps))
        self.grad_clip_norm = float(grad_clip_norm)
        self.use_amp = bool(amp and device.type == "cuda")
        self.early_stopping_patience = int(early_stopping_patience)
        self.eval_score_threshold = float(eval_score_threshold)
        self.eval_iou_threshold = float(eval_iou_threshold)
        self.image_size = int(image_size)
        self.is_faster_rcnn = bool(is_faster_rcnn)
        self.metadata = metadata or {}

        param_groups = self.model.get_param_groups(
            backbone_lr=backbone_lr,
            head_lr=head_lr,
            weight_decay=weight_decay,
        )
        self.optimizer = torch.optim.AdamW(param_groups)

        steps_per_epoch = max(1, math.ceil(len(self.train_loader) / self.grad_accum_steps))
        total_steps = steps_per_epoch * self.epochs
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=min(int(warmup_steps), total_steps),
            num_training_steps=total_steps,
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.best_map50 = -1.0
        self.epochs_without_improvement = 0
        self.history: list[dict[str, Any]] = []

    def _step_optimizer(self) -> None:
        if self.grad_clip_norm > 0.0:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        self.scheduler.step()

    def train_one_epoch(self, epoch: int) -> float:
        self.model.train()
        if self.criterion is not None:
            self.criterion.train()

        running_loss = 0.0
        num_batches = len(self.train_loader)
        self.optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}/{self.epochs}", leave=False)
        for step_idx, batch in enumerate(pbar, start=1):
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                if self.is_faster_rcnn:
                    images, targets = batch
                    gpu_images = [img.to(self.device, non_blocking=True) for img in images]
                    gpu_targets = [
                        {
                            "boxes": t["boxes"].to(self.device, non_blocking=True),
                            "labels": t["labels"].to(self.device, non_blocking=True),
                        }
                        for t in targets
                    ]
                    loss_dict = self.model(gpu_images, gpu_targets)
                    loss = sum(loss_dict.values())
                else:
                    pixel_values = batch["pixel_values"].to(self.device, non_blocking=True)
                    pixel_mask = batch["pixel_mask"].to(self.device, non_blocking=True)
                    targets = batch["labels"]
                    outputs = self.model(
                        pixel_values=pixel_values,
                        pixel_mask=pixel_mask,
                        labels=targets if outputs_need_labels(self.model) else None,
                    )
                    if outputs.get("loss") is not None:
                        loss = outputs["loss"]
                    elif self.criterion is not None:
                        loss, _ = self.criterion(outputs, targets)
                    else:
                        raise RuntimeError("Model returned no loss and no criterion was provided.")

            loss_value = float(loss.detach().item())
            running_loss += loss_value
            scaled_loss = loss / float(self.grad_accum_steps)
            self.scaler.scale(scaled_loss).backward()

            if step_idx % self.grad_accum_steps == 0 or step_idx == num_batches:
                self._step_optimizer()

            pbar.set_postfix(loss=f"{loss_value:.4f}")

        return running_loss / float(max(1, num_batches))

    @torch.no_grad()
    def validate(self) -> dict[str, Any]:
        if self.is_faster_rcnn:
            preds, gts = collect_faster_rcnn_predictions(
                self.model,
                self.val_loader,
                device=self.device,
                input_size=self.image_size,
            )
        else:
            preds, gts = collect_detr_predictions(
                self.model,
                self.val_loader,
                device=self.device,
            )
        return evaluate_detections(
            preds,
            gts,
            class_names=self.class_names,
            score_threshold=self.eval_score_threshold,
            iou_threshold=self.eval_iou_threshold,
        )

    def save_checkpoint(self, path: Path, epoch: int, val_metrics: dict[str, Any]) -> None:
        payload = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_map50": self.best_map50,
            "val_metrics": val_metrics,
            "metadata": self.metadata,
        }
        if self.criterion is not None:
            payload["criterion_state_dict"] = self.criterion.state_dict()
        torch.save(payload, path)

    def _write_history(self) -> None:
        json_path = self.output_dir / "history.json"
        with json_path.open("w", encoding="utf-8") as handle:
            json.dump(self.history, handle, indent=2)

        if not self.history:
            return
        csv_path = self.output_dir / "history.csv"
        fieldnames = list(self.history[0].keys())
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.history)

    def fit(self) -> dict[str, Any]:
        """Run full training loop with validation checkpointing and early stopping."""
        best_metrics: dict[str, Any] = {}

        for epoch in range(1, self.epochs + 1):
            train_loss = self.train_one_epoch(epoch)
            val_metrics = self.validate()
            overall = val_metrics["overall"]

            row = {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "val_mAP50": round(overall["mAP50"], 5),
                "val_mAP50_95": round(overall["mAP50-95"], 5),
                "val_precision": round(overall["precision"], 5),
                "val_recall": round(overall["recall"], 5),
                "val_f1": round(overall["f1"], 5),
            }
            self.history.append(row)
            self._write_history()

            print(
                f"Epoch {epoch:03d}/{self.epochs:03d} | "
                f"loss={train_loss:.4f} | "
                f"mAP50={overall['mAP50']:.4f} | "
                f"mAP50-95={overall['mAP50-95']:.4f} | "
                f"P={overall['precision']:.4f} | "
                f"R={overall['recall']:.4f} | "
                f"F1={overall['f1']:.4f}"
            )

            self.save_checkpoint(self.output_dir / "last.pt", epoch, val_metrics)

            if overall["mAP50"] > self.best_map50:
                self.best_map50 = overall["mAP50"]
                best_metrics = val_metrics
                self.epochs_without_improvement = 0
                self.save_checkpoint(self.output_dir / "best.pt", epoch, val_metrics)
            else:
                self.epochs_without_improvement += 1

            if (
                self.early_stopping_patience > 0
                and self.epochs_without_improvement >= self.early_stopping_patience
            ):
                print(
                    f"Early stopping triggered at epoch {epoch} "
                    f"(no mAP50 gain for {self.early_stopping_patience} epochs)."
                )
                break

        return {
            "best_val_mAP50": self.best_map50,
            "best_val_metrics": best_metrics,
            "checkpoint_path": str(self.output_dir / "best.pt"),
        }


def outputs_need_labels(model: nn.Module) -> bool:
    """DeformableDETR delegates loss computation to HF when labels are supplied."""
    unwrapped = getattr(model, "module", model)
    return unwrapped.__class__.__name__ == "DeformableDETR"
