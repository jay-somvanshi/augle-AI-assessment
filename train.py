"""Phase 2: custom CNN detector trained from scratch with a manual loop.

Model    : "RoboNet" - an anchor-free, CenterNet-style detector written from
           scratch (residual backbone + FPN-lite neck + 3 heads). No
           torchvision, no pretrained weights.
Loss     : custom multi-task loss = class-balanced penalty-reduced focal loss
           on Gaussian centre heatmaps + GIoU on decoded boxes + L1 on
           sub-pixel offsets + small L1 on log-size.
Loop     : hand-written (no Trainer): AMP on CUDA, gradient clipping with a
           non-finite guard, warmup + cosine LR (per-iteration), early
           stopping on val AP50, best/last checkpoints with full resume.
Tracking : TensorBoard - per-step losses/LR/grad-norm, per-epoch COCO mAP,
           per-class AP, weight/grad histograms, augmented training samples
           and validation predictions as images every epoch. A JSONL metrics
           log is also written for the Phase 3 auditor.

Usage:
    python train.py --epochs 80
    python train.py --overfit-batch          # sanity: loss must go ~0
    python train.py --analyze                # params + receptive field
    tensorboard --logdir runs
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import logging
import math
import platform
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812 - PyTorch convention
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from dataset import (CocoDetectionDataset, build_dataloader,
                     compute_channel_stats, transform_boxes_corners)

LOG = logging.getLogger("train")


@dataclass
class TrainConfig:
    train_ann: str = "data/annotations/instances_train.json"
    val_ann: str = "data/annotations/instances_val.json"
    images: str = "data/images"
    run_dir: str = "runs"
    run_name: str = ""
    image_size: int = 320
    stride: int = 4
    epochs: int = 80
    batch_size: int = 16
    lr: float = 2e-3
    min_lr_ratio: float = 0.05
    weight_decay: float = 5e-4
    warmup_epochs: int = 3
    grad_clip: float = 10.0
    patience: int = 15
    min_delta: float = 1e-3
    width: int = 32
    neck_channels: int = 96
    max_objects: int = 32
    focal_alpha: float = 2.0
    focal_beta: float = 4.0
    w_heatmap: float = 1.0
    w_giou: float = 2.0
    w_offset: float = 1.0
    w_logsize: float = 0.1
    class_balanced: bool = True
    workers: int = 2
    seed: int = 42
    deterministic: bool = True
    amp: bool = True
    log_images_every: int = 1
    resume: str = ""


# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
def set_seed(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)


def environment_report() -> dict:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda": torch.version.cuda,
        "device_name": (torch.cuda.get_device_name(0)
                        if torch.cuda.is_available() else "cpu"),
        "opencv": cv2.__version__,
        "numpy": np.__version__,
    }


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
def norm(channels: int) -> nn.GroupNorm:
    """GroupNorm: batch-size independent (batches here are 8-16 images)."""
    return nn.GroupNorm(num_groups=min(8, channels // 4),
                        num_channels=channels)


class ConvNormAct(nn.Sequential):
    def __init__(self, c_in: int, c_out: int, k: int = 3, stride: int = 1,
                 dilation: int = 1):
        super().__init__(
            nn.Conv2d(c_in, c_out, k, stride, padding=dilation * (k // 2),
                      dilation=dilation, bias=False),
            norm(c_out),
            nn.SiLU(inplace=True),
        )


class SqueezeExcite(nn.Module):
    """Channel attention: global context re-weights feature channels."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.fc1 = nn.Conv2d(channels, hidden, 1)
        self.fc2 = nn.Conv2d(hidden, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = F.adaptive_avg_pool2d(x, 1)
        w = torch.sigmoid(self.fc2(F.silu(self.fc1(w))))
        return x * w


class ResidualBlock(nn.Module):
    """Two 3x3 convs + SE, with an identity (or 1x1 projection) skip."""

    def __init__(self, c_in: int, c_out: int, stride: int = 1,
                 dilation: int = 1):
        super().__init__()
        self.conv1 = ConvNormAct(c_in, c_out, 3, stride)
        self.conv2 = nn.Sequential(
            nn.Conv2d(c_out, c_out, 3, 1, padding=dilation,
                      dilation=dilation, bias=False),
            norm(c_out))
        self.se = SqueezeExcite(c_out)
        self.skip = (nn.Identity() if stride == 1 and c_in == c_out else
                     nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride,
                                             bias=False), norm(c_out)))
        # Zero-init the last norm's scale so every block starts as identity:
        # stabilises from-scratch training of the residual stack.
        nn.init.zeros_(self.conv2[1].weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.se(self.conv2(self.conv1(x)))
        return F.silu(out + self.skip(x))


class Backbone(nn.Module):
    """Stride 2 stem + 4 residual stages -> features at strides 4..32."""

    def __init__(self, width: int = 32):
        super().__init__()
        c = [width * m for m in (1, 2, 4, 6, 8)]  # 32, 64, 128, 192, 256
        self.stem = nn.Sequential(ConvNormAct(3, c[0], 3, 2),
                                  ConvNormAct(c[0], c[0], 3, 1))
        self.stage1 = nn.Sequential(ResidualBlock(c[0], c[1], 2),
                                    ResidualBlock(c[1], c[1]))
        self.stage2 = nn.Sequential(ResidualBlock(c[1], c[2], 2),
                                    ResidualBlock(c[2], c[2]))
        self.stage3 = nn.Sequential(ResidualBlock(c[2], c[3], 2),
                                    ResidualBlock(c[3], c[3]))
        self.stage4 = nn.Sequential(ResidualBlock(c[3], c[4], 2),
                                    ResidualBlock(c[4], c[4], dilation=2))
        self.out_channels = c[1:]

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        c2 = self.stage1(self.stem(x))
        c3 = self.stage2(c2)
        c4 = self.stage3(c3)
        c5 = self.stage4(c4)
        return [c2, c3, c4, c5]


class FPNNeck(nn.Module):
    """Top-down pathway: semantic C5 context fused into high-res C2."""

    def __init__(self, in_channels: list[int], out_channels: int):
        super().__init__()
        self.lateral = nn.ModuleList(
            [nn.Conv2d(c, out_channels, 1) for c in in_channels])
        self.smooth = ConvNormAct(out_channels, out_channels, 3)

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        x = self.lateral[-1](feats[-1])
        for lateral, feat in zip(reversed(self.lateral[:-1]),
                                 reversed(feats[:-1]), strict=True):
            x = F.interpolate(x, size=feat.shape[-2:], mode="nearest")
            x = x + lateral(feat)
        return self.smooth(x)


def head(c_in: int, c_out: int, bias: float = 0.0) -> nn.Sequential:
    h = nn.Sequential(nn.Conv2d(c_in, 64, 3, padding=1), nn.SiLU(inplace=True),
                      nn.Conv2d(64, c_out, 1))
    nn.init.constant_(h[-1].bias, bias)
    return h


class RoboNet(nn.Module):
    """Anchor-free detector: per-class centre heatmap, box size, offset."""

    def __init__(self, num_classes: int, width: int = 32,
                 neck_channels: int = 96, prior: float = 0.01):
        super().__init__()
        self.backbone = Backbone(width)
        self.neck = FPNNeck(self.backbone.out_channels, neck_channels)
        # Focal-loss prior: start predicting p=0.01 everywhere so the huge
        # number of background cells does not swamp the first updates.
        self.heatmap = head(neck_channels, num_classes,
                            bias=-math.log((1 - prior) / prior))
        self.size = head(neck_channels, 2)
        self.offset = head(neck_channels, 2)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feat = self.neck(self.backbone(x))
        return {"heatmap": self.heatmap(feat), "size": self.size(feat),
                "offset": self.offset(feat)}


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def empirical_receptive_field(model: nn.Module, size: int = 320) -> int:
    """Gradient-based receptive field of the centre output cell (pixels)."""
    model.eval()
    x = torch.randn(1, 3, size, size, requires_grad=True)
    out = model(x)["heatmap"]
    h, w = out.shape[-2:]
    out[0, :, h // 2, w // 2].sum().backward()
    grad = x.grad.abs().sum(1)[0]
    ys, xs = torch.nonzero(grad > grad.max() * 1e-6, as_tuple=True)
    return int(max(ys.max() - ys.min(), xs.max() - xs.min()) + 1)


# --------------------------------------------------------------------------
# Target encoding
# --------------------------------------------------------------------------
def gaussian_radius(height: float, width: float,
                    min_overlap: float = 0.7) -> float:
    """Largest centre shift that keeps IoU >= min_overlap (CornerNet).

    Solves the three quadratic cases (both corners in/out of the GT box)
    and takes the smallest admissible radius.
    """
    a1, b1 = 1, height + width
    c1 = width * height * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 + math.sqrt(b1 ** 2 - 4 * a1 * c1)) / 2
    a2, b2 = 4, 2 * (height + width)
    c2 = (1 - min_overlap) * width * height
    r2 = (b2 + math.sqrt(b2 ** 2 - 4 * a2 * c2)) / 2
    a3, b3 = 4 * min_overlap, -2 * min_overlap * (height + width)
    c3 = (min_overlap - 1) * width * height
    r3 = (b3 + math.sqrt(b3 ** 2 - 4 * a3 * c3)) / 2
    return min(r1, r2, r3)


def draw_gaussian(heatmap: np.ndarray, cx: int, cy: int,
                  radius: int) -> None:
    diameter = 2 * radius + 1
    sigma = diameter / 6
    ys, xs = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    gauss = np.exp(-(xs * xs + ys * ys) / (2 * sigma * sigma))
    h, w = heatmap.shape
    left, right = min(cx, radius), min(w - cx, radius + 1)
    top, bottom = min(cy, radius), min(h - cy, radius + 1)
    region = heatmap[cy - top:cy + bottom, cx - left:cx + right]
    patch = gauss[radius - top:radius + bottom, radius - left:radius + right]
    np.maximum(region, patch, out=region)


def encode_targets(targets: list[dict], num_classes: int, image_size: int,
                   stride: int, max_objects: int) -> dict[str, torch.Tensor]:
    """Boxes -> dense heatmaps + sparse regression targets at centres."""
    out = image_size // stride
    batch = len(targets)
    heatmap = np.zeros((batch, num_classes, out, out), np.float32)
    index = np.zeros((batch, max_objects), np.int64)
    boxes = np.zeros((batch, max_objects, 4), np.float32)
    offset = np.zeros((batch, max_objects, 2), np.float32)
    valid = np.zeros((batch, max_objects), np.float32)
    for b, tgt in enumerate(targets):
        tb = tgt["boxes"].numpy()
        tl = tgt["labels"].numpy()
        order = np.argsort(-(tb[:, 2] - tb[:, 0]) * (tb[:, 3] - tb[:, 1]))
        for k, i in enumerate(order[:max_objects]):
            x1, y1, x2, y2 = tb[i] / stride
            w, h = x2 - x1, y2 - y1
            if w <= 0 or h <= 0:
                continue
            centre = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
            ci = np.clip(centre.astype(np.int64), 0, out - 1)
            radius = max(0, int(gaussian_radius(h, w)))
            draw_gaussian(heatmap[b, tl[i]], int(ci[0]), int(ci[1]), radius)
            index[b, k] = ci[1] * out + ci[0]
            boxes[b, k] = tb[i]
            offset[b, k] = centre - ci
            valid[b, k] = 1.0
    return {"heatmap": torch.from_numpy(heatmap),
            "index": torch.from_numpy(index),
            "boxes": torch.from_numpy(boxes),
            "offset": torch.from_numpy(offset),
            "valid": torch.from_numpy(valid)}


# --------------------------------------------------------------------------
# Loss
# --------------------------------------------------------------------------
def gather(feature: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """(B, C, H, W) gathered at flat indices (B, K) -> (B, K, C)."""
    b, c = feature.shape[:2]
    flat = feature.view(b, c, -1).permute(0, 2, 1)
    return flat.gather(1, index.unsqueeze(-1).expand(-1, -1, c))


def generalized_iou(pred: torch.Tensor, gt: torch.Tensor,
                    eps: float = 1e-7) -> torch.Tensor:
    """GIoU for (..., 4) xyxy boxes. 1 = perfect, -1 = far apart."""
    ix1 = torch.max(pred[..., 0], gt[..., 0])
    iy1 = torch.max(pred[..., 1], gt[..., 1])
    ix2 = torch.min(pred[..., 2], gt[..., 2])
    iy2 = torch.min(pred[..., 3], gt[..., 3])
    inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
    area_p = (pred[..., 2] - pred[..., 0]) * (pred[..., 3] - pred[..., 1])
    area_g = (gt[..., 2] - gt[..., 0]) * (gt[..., 3] - gt[..., 1])
    union = area_p + area_g - inter + eps
    iou = inter / union
    cx1 = torch.min(pred[..., 0], gt[..., 0])
    cy1 = torch.min(pred[..., 1], gt[..., 1])
    cx2 = torch.max(pred[..., 2], gt[..., 2])
    cy2 = torch.max(pred[..., 3], gt[..., 3])
    hull = (cx2 - cx1) * (cy2 - cy1) + eps
    return iou - (hull - union) / hull


class DetectionLoss(nn.Module):
    """Custom multi-task loss for the centre-based detector."""

    def __init__(self, cfg: TrainConfig, class_weights: torch.Tensor):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("class_weights", class_weights.view(1, -1, 1, 1))

    def focal(self, logits: torch.Tensor,
              target: torch.Tensor) -> torch.Tensor:
        """Penalty-reduced focal loss (Law & Deng, CornerNet).

        Positives: cells where the Gaussian peaks (==1). Negatives near a
        centre are down-weighted by (1 - target)^beta, so the network is not
        punished for firing one cell next to the true centre.
        """
        a, b = self.cfg.focal_alpha, self.cfg.focal_beta
        # log-sigmoid is numerically stable for very negative/positive logits
        log_p = F.logsigmoid(logits)
        log_1mp = F.logsigmoid(-logits)
        p = log_p.exp()
        pos = target.eq(1).float()
        neg = 1.0 - pos
        pos_loss = -log_p * (1 - p) ** a * pos
        neg_loss = -log_1mp * p ** a * (1 - target) ** b * neg
        loss = (pos_loss + neg_loss) * self.class_weights
        return loss.sum() / pos.sum().clamp(min=1.0)

    def forward(self, outputs: dict[str, torch.Tensor],
                enc: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        stride = self.cfg.stride
        heatmap = outputs["heatmap"].float()
        size = outputs["size"].float()
        offset = outputs["offset"].float()
        out_w = heatmap.shape[-1]

        l_heat = self.focal(heatmap, enc["heatmap"])
        valid = enc["valid"]
        n = valid.sum().clamp(min=1.0)
        pred_off = gather(offset, enc["index"])
        pred_logsize = gather(size, enc["index"]).clamp(-6, 6)
        cx = (enc["index"] % out_w).float() + pred_off[..., 0]
        cy = (enc["index"] // out_w).float() + pred_off[..., 1]
        wh = pred_logsize.exp()
        pred_boxes = torch.stack([cx - wh[..., 0] / 2, cy - wh[..., 1] / 2,
                                  cx + wh[..., 0] / 2, cy + wh[..., 1] / 2],
                                 -1) * stride
        gt = enc["boxes"]
        l_giou = ((1 - generalized_iou(pred_boxes, gt)) * valid).sum() / n
        l_off = (F.l1_loss(pred_off, enc["offset"], reduction="none")
                 .sum(-1) * valid).sum() / n
        gt_wh = ((gt[..., 2:] - gt[..., :2]) / stride).clamp(min=1e-3)
        l_size = (F.l1_loss(pred_logsize, gt_wh.log(), reduction="none")
                  .sum(-1) * valid).sum() / n
        total = (self.cfg.w_heatmap * l_heat + self.cfg.w_giou * l_giou
                 + self.cfg.w_offset * l_off + self.cfg.w_logsize * l_size)
        return {"total": total, "heatmap": l_heat, "giou": l_giou,
                "offset": l_off, "logsize": l_size}


def class_weights_from(dataset: CocoDetectionDataset,
                       enabled: bool) -> torch.Tensor:
    """sqrt inverse-frequency weights, normalised to mean 1."""
    counts = np.ones(dataset.num_classes)
    for anns in dataset.anns_by_image.values():
        for ann in anns:
            counts[dataset.cat_to_label[ann["category_id"]]] += 1
    if not enabled:
        return torch.ones(dataset.num_classes)
    w = np.sqrt(counts.sum() / (len(counts) * counts))
    return torch.tensor(w / w.mean(), dtype=torch.float32)


# --------------------------------------------------------------------------
# Decoding + COCO evaluation
# --------------------------------------------------------------------------
@torch.no_grad()
def decode(outputs: dict[str, torch.Tensor], stride: int, k: int = 100,
           threshold: float = 0.01):
    """Heatmap peaks (3x3 max-pool NMS) -> per-image boxes/scores/labels."""
    heat = torch.sigmoid(outputs["heatmap"].float())
    peaks = (F.max_pool2d(heat, 3, 1, 1) == heat).float() * heat
    b, c, h, w = peaks.shape
    scores, idx = peaks.view(b, -1).topk(min(k, c * h * w))
    labels = idx // (h * w)
    cell = idx % (h * w)
    off = gather(outputs["offset"].float(), cell)
    wh = gather(outputs["size"].float(), cell).clamp(-6, 6).exp()
    cx = (cell % w).float() + off[..., 0]
    cy = (cell // w).float() + off[..., 1]
    boxes = torch.stack([cx - wh[..., 0] / 2, cy - wh[..., 1] / 2,
                         cx + wh[..., 0] / 2, cy + wh[..., 1] / 2],
                        -1) * stride
    results = []
    for i in range(b):
        keep = scores[i] > threshold
        results.append({"boxes": boxes[i][keep].cpu(),
                        "scores": scores[i][keep].cpu(),
                        "labels": labels[i][keep].cpu()})
    return results


def to_coco_results(dets: list[dict], targets: list[dict],
                    cat_ids: list[int]) -> list[dict]:
    """Map network-space boxes back to original image coordinates."""
    out = []
    for det, tgt in zip(dets, targets, strict=True):
        if len(det["boxes"]) == 0:
            continue
        inv = tgt["inv_matrix"].double().numpy()
        h, w = tgt["orig_size"]
        boxes = transform_boxes_corners(det["boxes"].double().numpy(), inv)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
        for box, score, label in zip(boxes, det["scores"].tolist(),
                                     det["labels"].tolist(), strict=True):
            bw, bh = box[2] - box[0], box[3] - box[1]
            if bw <= 0 or bh <= 0:
                continue
            out.append({"image_id": tgt["image_id"],
                        "category_id": cat_ids[label],
                        "bbox": [float(box[0]), float(box[1]),
                                 float(bw), float(bh)],
                        "score": float(score)})
    return out


def coco_evaluate(gt_path: str, results: list[dict],
                  class_names: list[str]) -> dict[str, float]:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    zero = {"AP": 0.0, "AP50": 0.0, "AP75": 0.0, "AR100": 0.0}
    zero.update({f"AP50_{n}": 0.0 for n in class_names})
    if not results:
        return zero
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(gt_path)
        dt = gt.loadRes(results)
        ev = COCOeval(gt, dt, iouType="bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    metrics = {"AP": ev.stats[0], "AP50": ev.stats[1], "AP75": ev.stats[2],
               "AR100": ev.stats[8]}
    precision = ev.eval["precision"]  # [T, R, K, A, M]
    for k, name in enumerate(class_names):
        p = precision[0, :, k, 0, -1]
        p = p[p > -1]
        metrics[f"AP50_{name}"] = float(p.mean()) if p.size else 0.0
    return {k: max(0.0, float(v)) for k, v in metrics.items()}


# --------------------------------------------------------------------------
# Training utilities
# --------------------------------------------------------------------------
class EarlyStopping:
    """Stop when the monitored metric has not improved for `patience`."""

    def __init__(self, patience: int, min_delta: float, mode: str = "max"):
        self.patience = patience
        self.min_delta = min_delta
        self.sign = 1.0 if mode == "max" else -1.0
        self.best = -math.inf
        self.best_epoch = -1
        self.bad_epochs = 0

    def step(self, value: float, epoch: int) -> bool:
        """Returns True if this epoch is a new best."""
        score = self.sign * value
        if score > self.best + self.min_delta:
            self.best, self.best_epoch, self.bad_epochs = score, epoch, 0
            return True
        self.bad_epochs += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.bad_epochs >= self.patience

    def state_dict(self) -> dict:
        return dict(self.__dict__)

    def load_state_dict(self, state: dict) -> None:
        self.__dict__.update(state)


def build_optimizer(model: nn.Module, cfg: TrainConfig):
    """AdamW; no weight decay on norm scales and biases."""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (no_decay if param.ndim <= 1 or name.endswith(".bias")
         else decay).append(param)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}], lr=cfg.lr)


def build_scheduler(optimizer, cfg: TrainConfig, steps_per_epoch: int):
    """Linear warmup then cosine decay to min_lr_ratio, stepped per batch."""
    warmup = max(1, cfg.warmup_epochs * steps_per_epoch)
    total = max(warmup + 1, cfg.epochs * steps_per_epoch)

    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / (total - warmup))
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def move_encoded(enc: dict, device: torch.device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in enc.items()}


def draw_boxes_grid(dataset: CocoDetectionDataset, images: torch.Tensor,
                    boxes_list: list, labels_list: list,
                    scores_list: list | None = None, n: int = 8,
                    score_thr: float = 0.3) -> np.ndarray:
    """Grid (HWC uint8 RGB) of images with boxes for TensorBoard/README."""
    colors = [(231, 76, 60), (46, 204, 113), (52, 152, 219)]
    tiles = []
    for i in range(min(n, len(images))):
        img = dataset.denormalize(images[i]).copy()
        scores = scores_list[i] if scores_list is not None else None
        pairs = zip(boxes_list[i], labels_list[i], strict=True)
        for j, (box, label) in enumerate(pairs):
            if scores is not None and scores[j] < score_thr:
                continue
            x1, y1, x2, y2 = (int(v) for v in box)
            color = colors[int(label) % 3]
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            text = dataset.class_names[int(label)]
            if scores is not None:
                text += f" {float(scores[j]):.2f}"
            cv2.putText(img, text, (x1 + 2, max(12, y1 + 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
        tiles.append(img)
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[r:r + 4]) for r in range(0, len(tiles), 4)]
    return np.vstack(rows)


# --------------------------------------------------------------------------
# Trainer (plain functions around a small state object)
# --------------------------------------------------------------------------
class Trainer:
    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg
        set_seed(cfg.seed, cfg.deterministic)
        self.device = torch.device("cuda" if torch.cuda.is_available()
                                   else "cpu")
        self.amp = cfg.amp and self.device.type == "cuda"
        stats_path = Path("data") / "channel_stats.json"
        if not stats_path.exists():
            compute_channel_stats(Path(cfg.train_ann), Path(cfg.images))
        self.train_ds = CocoDetectionDataset(
            cfg.train_ann, cfg.images, cfg.image_size, train=True,
            return_masks=False, seed=cfg.seed)
        self.val_ds = CocoDetectionDataset(
            cfg.val_ann, cfg.images, cfg.image_size, train=False,
            return_masks=False)
        self.train_dl = build_dataloader(self.train_ds, cfg.batch_size, True,
                                         cfg.workers, cfg.seed)
        self.val_dl = build_dataloader(self.val_ds, cfg.batch_size, False,
                                       cfg.workers, cfg.seed)
        self.num_classes = self.train_ds.num_classes
        self.model = RoboNet(self.num_classes, cfg.width,
                             cfg.neck_channels).to(self.device)
        weights = class_weights_from(self.train_ds, cfg.class_balanced)
        self.criterion = DetectionLoss(cfg, weights).to(self.device)
        self.optimizer = build_optimizer(self.model, cfg)
        self.scheduler = build_scheduler(self.optimizer, cfg,
                                         len(self.train_dl))
        self.scaler = torch.amp.GradScaler(self.device.type,
                                           enabled=self.amp)
        self.stopper = EarlyStopping(cfg.patience, cfg.min_delta, "max")
        self.start_epoch = 0
        self.global_step = 0
        name = cfg.run_name or time.strftime("robonet_%Y%m%d_%H%M%S")
        self.run_dir = Path(cfg.run_dir) / name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(str(self.run_dir))
        self.metrics_path = self.run_dir / "metrics.jsonl"
        if cfg.resume:
            self.load_checkpoint(Path(cfg.resume))
        (self.run_dir / "config.json").write_text(
            json.dumps(asdict(cfg), indent=1))
        (self.run_dir / "environment.json").write_text(
            json.dumps(environment_report(), indent=1))
        LOG.info("device=%s amp=%s params=%.2fM train=%d val=%d classes=%s "
                 "class_weights=%s", self.device, self.amp,
                 count_parameters(self.model) / 1e6, len(self.train_ds),
                 len(self.val_ds), self.train_ds.class_names,
                 [round(w, 3) for w in weights.tolist()])

    # -- one optimisation step ---------------------------------------------
    def train_step(self, images: torch.Tensor, targets: list[dict]):
        enc = move_encoded(encode_targets(
            targets, self.num_classes, self.cfg.image_size, self.cfg.stride,
            self.cfg.max_objects), self.device)
        images = images.to(self.device, non_blocking=True)
        with torch.autocast(self.device.type, dtype=torch.float16,
                            enabled=self.amp):
            outputs = self.model(images)
        losses = self.criterion(outputs, enc)  # loss math in fp32
        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(losses["total"]).backward()
        if self.global_step == 0:
            self.check_gradients()
        self.scaler.unscale_(self.optimizer)  # clip true, unscaled grads
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                                                   self.cfg.grad_clip)
        if torch.isfinite(grad_norm):
            self.scaler.step(self.optimizer)
        else:
            LOG.warning("non-finite grad norm at step %d - update skipped",
                        self.global_step)
        self.scaler.update()
        self.scheduler.step()
        return {k: v.item() for k, v in losses.items()}, float(grad_norm)

    def check_gradients(self) -> None:
        """Fail fast if any trainable parameter is cut off from the loss."""
        missing = [n for n, p in self.model.named_parameters()
                   if p.requires_grad and p.grad is None]
        if missing:
            raise RuntimeError(f"parameters without gradient: {missing[:5]}")
        LOG.info("gradient check ok: all %d tensors receive gradients",
                 sum(1 for _ in self.model.parameters()))

    def train_epoch(self, epoch: int) -> dict[str, float]:
        self.model.train()
        totals: dict[str, float] = {}
        n = 0
        for step, (images, targets) in enumerate(self.train_dl):
            if step == 0 and epoch % self.cfg.log_images_every == 0:
                grid = draw_boxes_grid(
                    self.train_ds, images,
                    [t["boxes"].numpy() for t in targets],
                    [t["labels"].numpy() for t in targets])
                self.writer.add_image("train/augmented_samples", grid, epoch,
                                      dataformats="HWC")
            losses, grad_norm = self.train_step(images, targets)
            for k, v in losses.items():
                totals[k] = totals.get(k, 0.0) + v
                self.writer.add_scalar(f"train_step/{k}", v, self.global_step)
            self.writer.add_scalar("train_step/grad_norm", grad_norm,
                                   self.global_step)
            self.writer.add_scalar("train_step/lr",
                                   self.optimizer.param_groups[0]["lr"],
                                   self.global_step)
            self.global_step += 1
            n += 1
        return {k: v / max(n, 1) for k, v in totals.items()}

    @torch.no_grad()
    def evaluate(self, epoch: int, log_images: bool = True):
        self.model.eval()
        totals: dict[str, float] = {}
        results: list[dict] = []
        n = 0
        first = None
        for images, targets in self.val_dl:
            enc = move_encoded(encode_targets(
                targets, self.num_classes, self.cfg.image_size,
                self.cfg.stride, self.cfg.max_objects), self.device)
            with torch.autocast(self.device.type, dtype=torch.float16,
                                enabled=self.amp):
                outputs = self.model(images.to(self.device))
            losses = self.criterion(outputs, enc)
            for k, v in losses.items():
                totals[k] = totals.get(k, 0.0) + v.item()
            n += 1
            dets = decode(outputs, self.cfg.stride)
            results += to_coco_results(dets, targets, self.val_ds.cat_ids)
            if first is None:
                first = (images, dets)
        metrics = coco_evaluate(self.cfg.val_ann, results,
                                self.val_ds.class_names)
        val_losses = {k: v / max(n, 1) for k, v in totals.items()}
        if log_images and first is not None:
            images, dets = first
            grid = draw_boxes_grid(self.val_ds, images,
                                   [d["boxes"].numpy() for d in dets],
                                   [d["labels"].numpy() for d in dets],
                                   [d["scores"].numpy() for d in dets])
            self.writer.add_image("val/predictions", grid, epoch,
                                  dataformats="HWC")
            self.last_val_grid = grid
        return val_losses, metrics

    # -- checkpoints -------------------------------------------------------
    def save_checkpoint(self, path: Path, epoch: int) -> None:
        torch.save({
            "epoch": epoch, "global_step": self.global_step,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "stopper": self.stopper.state_dict(),
            "config": asdict(self.cfg),
            "class_names": self.train_ds.class_names,
            "cat_ids": self.train_ds.cat_ids,
            "rng": {"torch": torch.get_rng_state(),
                    "numpy": np.random.get_state(),
                    "python": random.getstate()},
        }, path)

    def load_checkpoint(self, path: Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scheduler.load_state_dict(ckpt["scheduler"])
        self.scaler.load_state_dict(ckpt["scaler"])
        self.stopper.load_state_dict(ckpt["stopper"])
        torch.set_rng_state(ckpt["rng"]["torch"])
        np.random.set_state(ckpt["rng"]["numpy"])
        random.setstate(ckpt["rng"]["python"])
        self.start_epoch = ckpt["epoch"] + 1
        self.global_step = ckpt["global_step"]
        LOG.info("resumed from %s at epoch %d", path, self.start_epoch)

    # -- main loop ---------------------------------------------------------
    def fit(self) -> dict:
        history = []
        stop_reason = "max_epochs"
        for epoch in range(self.start_epoch, self.cfg.epochs):
            t0 = time.time()
            train_losses = self.train_epoch(epoch)
            val_losses, metrics = self.evaluate(epoch)
            is_best = self.stopper.step(metrics["AP50"], epoch)
            record = {
                "epoch": epoch, "lr": self.optimizer.param_groups[0]["lr"],
                "time_s": round(time.time() - t0, 2),
                **{f"train_{k}": round(v, 5) for k, v in train_losses.items()},
                **{f"val_{k}": round(v, 5) for k, v in val_losses.items()},
                **{k: round(v, 5) for k, v in metrics.items()},
                "is_best": is_best,
                "epochs_without_improvement": self.stopper.bad_epochs,
            }
            history.append(record)
            with open(self.metrics_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
            self.log_epoch(epoch, train_losses, val_losses, metrics)
            self.save_checkpoint(self.run_dir / "last.pt", epoch)
            if is_best:
                self.save_checkpoint(self.run_dir / "best.pt", epoch)
            LOG.info("epoch %3d | train %.3f | val %.3f | AP50 %.3f | AP "
                     "%.3f | lr %.2e | %.0fs%s", epoch,
                     train_losses["total"], val_losses["total"],
                     metrics["AP50"], metrics["AP"], record["lr"],
                     record["time_s"], "  *best*" if is_best else "")
            if self.stopper.should_stop:
                stop_reason = (f"early_stopping (no AP50 gain > "
                               f"{self.cfg.min_delta} for "
                               f"{self.cfg.patience} epochs)")
                LOG.info("early stopping at epoch %d (best epoch %d)",
                         epoch, self.stopper.best_epoch)
                break
        return self.finish(history, stop_reason)

    def log_epoch(self, epoch, train_losses, val_losses, metrics) -> None:
        for k in train_losses:
            self.writer.add_scalars(f"loss/{k}", {
                "train": train_losses[k], "val": val_losses[k]}, epoch)
        for k, v in metrics.items():
            self.writer.add_scalar(f"metrics/{k}", v, epoch)
        if epoch % 10 == 0:
            for name, p in self.model.named_parameters():
                if p.grad is not None and ("head" in name or "stage4" in name
                                           or "heatmap" in name):
                    self.writer.add_histogram(f"weights/{name}", p, epoch)
                    self.writer.add_histogram(f"grads/{name}", p.grad, epoch)
        self.writer.flush()

    def finish(self, history: list[dict], stop_reason: str) -> dict:
        best = Path(self.run_dir / "best.pt")
        if best.exists():
            ckpt = torch.load(best, map_location=self.device,
                              weights_only=False)
            self.model.load_state_dict(ckpt["model"])
        _, metrics = self.evaluate(len(history), log_images=True)
        summary = {
            "run_dir": str(self.run_dir), "stop_reason": stop_reason,
            "epochs_run": len(history),
            "best_epoch": self.stopper.best_epoch,
            "best_val_metrics": metrics,
            "params": count_parameters(self.model),
            "device": str(self.device),
        }
        (self.run_dir / "summary.json").write_text(json.dumps(summary,
                                                              indent=1))
        out = Path("outputs")
        out.mkdir(exist_ok=True)
        (out / "training_metrics.jsonl").write_text(
            self.metrics_path.read_text(encoding="utf-8"), encoding="utf-8")
        (out / "training_summary.json").write_text(json.dumps(summary,
                                                              indent=1))
        if hasattr(self, "last_val_grid"):
            Path("docs").mkdir(exist_ok=True)
            cv2.imwrite("docs/val_predictions.jpg",
                        cv2.cvtColor(self.last_val_grid, cv2.COLOR_RGB2BGR))
        plot_curves(self.metrics_path, Path("docs") / "training_curves.png")
        self.writer.close()
        LOG.info("done: %s", json.dumps(summary))
        return summary


def plot_curves(metrics_path: Path, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [json.loads(line) for line in
            metrics_path.read_text(encoding="utf-8").splitlines() if line]
    if not rows:
        return
    ep = [r["epoch"] for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(ep, [r["train_total"] for r in rows], label="train")
    ax[0].plot(ep, [r["val_total"] for r in rows], label="val")
    ax[0].set_title("total loss")
    ax[0].legend()
    ax[1].plot(ep, [r["AP50"] for r in rows], label="AP50")
    ax[1].plot(ep, [r["AP"] for r in rows], label="AP@[.5:.95]")
    for key in [k for k in rows[0] if k.startswith("AP50_")]:
        ax[1].plot(ep, [r[key] for r in rows], "--", alpha=0.6,
                   label=key.replace("AP50_", ""))
    ax[1].set_title("validation COCO AP")
    ax[1].legend(fontsize=8)
    ax[2].plot(ep, [r["lr"] for r in rows])
    ax[2].set_title("learning rate (end of epoch)")
    for a in ax:
        a.set_xlabel("epoch")
        a.grid(alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def overfit_one_batch(cfg: TrainConfig, steps: int = 150) -> None:
    """Sanity check: a correct model + loss must memorise one batch."""
    cfg.workers = 0
    trainer = Trainer(cfg)
    trainer.train_ds.train = False  # fixed inputs
    images, targets = next(iter(trainer.train_dl))
    trainer.model.train()
    for step in range(steps):
        losses, gn = trainer.train_step(images, targets)
        if step % 25 == 0 or step == steps - 1:
            LOG.info("overfit step %3d | total %.4f | heat %.4f | giou %.4f "
                     "| grad %.2f", step, losses["total"], losses["heatmap"],
                     losses["giou"], gn)


def parse_args(
        argv: list[str] | None) -> tuple[TrainConfig, argparse.Namespace]:
    p = argparse.ArgumentParser(description="Train RoboNet from scratch")
    for name, default in asdict(TrainConfig()).items():
        flag = "--" + name.replace("_", "-")
        if isinstance(default, bool):
            p.add_argument(flag, type=lambda s: s.lower() in ("1", "true",
                                                              "yes"),
                           default=default)
        else:
            p.add_argument(flag, type=type(default), default=default)
    p.add_argument("--overfit-batch", action="store_true")
    p.add_argument("--analyze", action="store_true")
    args = p.parse_args(argv)
    fields = asdict(TrainConfig()).keys()
    return TrainConfig(**{k: getattr(args, k) for k in fields}), args


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)-7s | %(message)s",
                        datefmt="%H:%M:%S")
    cfg, args = parse_args(argv)
    if args.analyze:
        model = RoboNet(3, cfg.width, cfg.neck_channels)
        rf = empirical_receptive_field(model, cfg.image_size)
        out = model(torch.zeros(1, 3, cfg.image_size, cfg.image_size))
        print(f"parameters: {count_parameters(model):,}")
        print("output shapes:", {k: tuple(v.shape) for k, v in out.items()})
        print(f"empirical receptive field of one output cell: {rf}px "
              f"(input {cfg.image_size}px)")
        return 0
    if args.overfit_batch:
        overfit_one_batch(cfg)
        return 0
    Trainer(cfg).fit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
