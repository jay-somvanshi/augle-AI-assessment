"""Phase 3: agentic RAG auditor for the COCO dataset and the training log.

Architecture
------------
1. Ingestion   - the COCO JSON (+ train/val splits) and the training metrics
                 log are turned into *semantic* chunks (one per image, one per
                 category, one per 5-epoch window, overview/summary chunks)
                 instead of blind fixed-size slices of raw JSON, so every
                 retrieved chunk is a self-contained, citable fact sheet.
2. Indexing    - chunks are embedded (Ollama ``nomic-embed-text`` through the
                 OpenAI-compatible API, or an offline hashing embedder) into a
                 small persisted numpy vector store. A BM25 index is built next
                 to it; queries are answered with hybrid retrieval fused by
                 Reciprocal Rank Fusion (exact tokens such as file names and
                 class names matter for structured data).
3. Agent       - an OpenAI-compatible chat model with function calling. Every
                 question is pre-grounded with the top retrieved chunks; the
                 model may then call the custom tools below (which parse the
                 JSON and compute areas with the shoelace formula) and must
                 cite ``[doc:<id>]`` / ``[tool:<name>]`` for every claim.
4. Grounding   - after answering, every citation is checked against the
                 chunks that were actually retrieved and the tools that were
                 actually called.

Tools: compute_area_statistics, find_small_boxes, analyze_class_balance,
detect_annotation_anomalies, summarize_training, search_knowledge_base.

Usage:
    python llm_auditor.py --demo
    python llm_auditor.py --query "Is the dataset class-imbalanced?"
    python llm_auditor.py --interactive
    python llm_auditor.py --tool find_small_boxes --args '{"limit": 5}'
Backend (any OpenAI-compatible server; defaults to local Ollama):
    --base-url http://localhost:11434/v1 --model qwen2.5:7b
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import logging
import math
import os
import re
import sys
import textwrap
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median

import numpy as np

LOG = logging.getLogger("auditor")

ANN_DIR = Path("data") / "annotations"
DEFAULT_COCO = ANN_DIR / "instances_all.json"
DEFAULT_METRICS = Path("outputs") / "training_metrics.jsonl"
DEFAULT_SUMMARY = Path("outputs") / "training_summary.json"
INDEX_DIR = Path(".audit_index")
CHUNKER_VERSION = "v3"


# ==========================================================================
# 1. Data layer: parse the JSON once, derive per-annotation geometry
# ==========================================================================
def shoelace_area(flat: list[float]) -> float:
    """Polygon area from a flat [x1, y1, x2, y2, ...] list."""
    xs = np.asarray(flat[0::2], dtype=np.float64)
    ys = np.asarray(flat[1::2], dtype=np.float64)
    return float(0.5 * abs(np.dot(xs, np.roll(ys, -1))
                           - np.dot(ys, np.roll(xs, -1))))


def iou_xywh(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else 0.0


class AuditData:
    """Parsed COCO annotations + training log, shared by tools and chunker."""

    def __init__(self, coco_path: Path, metrics_path: Path,
                 summary_path: Path):
        self.coco_path = coco_path
        self.metrics_path = metrics_path
        self.summary_path = summary_path
        self.coco = json.loads(coco_path.read_text(encoding="utf-8"))
        self.categories = {c["id"]: c["name"]
                           for c in self.coco["categories"]}
        self.licenses = {lic["id"]: lic for lic in self.coco["licenses"]}
        self.images = {img["id"]: img for img in self.coco["images"]}
        self.split_of = self._load_splits()
        self.rows = [self._row(a) for a in self.coco["annotations"]]
        self.by_image: dict[int, list[dict]] = defaultdict(list)
        for row in self.rows:
            self.by_image[row["image_id"]].append(row)
        self.epochs = self._load_metrics()
        self.summary = (json.loads(summary_path.read_text(encoding="utf-8"))
                        if summary_path.exists() else {})

    def _load_splits(self) -> dict[int, str]:
        split_of = {}
        for split in ("train", "val"):
            path = self.coco_path.parent / f"instances_{split}.json"
            if path.exists():
                data = json.loads(path.read_text(encoding="utf-8"))
                split_of.update({img["id"]: split for img in data["images"]})
        return split_of

    def _row(self, ann: dict) -> dict:
        img = self.images[ann["image_id"]]
        x, y, w, h = ann["bbox"]
        img_area = img["width"] * img["height"]
        polys = ann["segmentation"] if isinstance(ann["segmentation"],
                                                  list) else []
        mask_area = sum(shoelace_area(p) for p in polys)
        bbox_area = w * h
        return {
            "ann_id": ann["id"], "image_id": ann["image_id"],
            "file_name": img["file_name"],
            "category": self.categories[ann["category_id"]],
            "split": self.split_of.get(ann["image_id"], "unsplit"),
            "bbox": [round(v, 1) for v in ann["bbox"]],
            "bbox_area": bbox_area,
            "rel_area": bbox_area / img_area,
            "mask_area": mask_area,
            "stored_area": ann["area"],
            "fill_ratio": mask_area / bbox_area if bbox_area > 0 else 0.0,
            "aspect": max(w, h) / max(min(w, h), 1e-6),
            "score": ann.get("score"),
            "mask_quality": ann.get("mask_quality"),
            "mask_box_iou": ann.get("mask_box_iou"),
            "box_source": ann.get("box_source", ""),
            "img_w": img["width"], "img_h": img["height"],
        }

    def _load_metrics(self) -> list[dict]:
        if not self.metrics_path.exists():
            return []
        return [json.loads(line) for line in self.metrics_path.read_text(
            encoding="utf-8").splitlines() if line.strip()]

    def select(self, category: str | None = None,
               split: str | None = None) -> list[dict]:
        rows = self.rows
        if category:
            rows = [r for r in rows if r["category"] == category]
        if split:
            rows = [r for r in rows if r["split"] == split]
        return rows

    def fingerprint(self) -> str:
        h = hashlib.sha256(CHUNKER_VERSION.encode())
        for path in (self.coco_path, self.metrics_path, self.summary_path):
            if path.exists():
                h.update(path.read_bytes())
        return h.hexdigest()[:16]


# ==========================================================================
# 2. Tools (pure functions over AuditData -> JSON-serialisable dicts)
# ==========================================================================
def _ann_brief(r: dict) -> dict:
    return {"ann_id": r["ann_id"], "doc_id": f"image-{r['image_id']:04d}",
            "file": r["file_name"],
            "category": r["category"], "split": r["split"],
            "bbox_xywh": r["bbox"], "bbox_area_px": round(r["bbox_area"]),
            "pct_of_image": round(100 * r["rel_area"], 3),
            "detector_score": r["score"], "mask_box_iou": r["mask_box_iou"]}


def _check_category(data: AuditData, category: str | None) -> str | None:
    if category and category not in data.categories.values():
        raise ValueError(f"unknown category '{category}', valid: "
                         f"{sorted(data.categories.values())}")
    return category or None


def compute_area_statistics(data: AuditData, category: str | None = None,
                            split: str | None = None) -> dict:
    """Box and mask area distribution per category (pixels and % image)."""
    category = _check_category(data, category)
    out = {}
    names = [category] if category else sorted(data.categories.values())
    for name in names:
        rows = data.select(name, split)
        if not rows:
            out[name] = {"count": 0}
            continue
        box = [r["bbox_area"] for r in rows]
        rel = [100 * r["rel_area"] for r in rows]
        fill = [r["fill_ratio"] for r in rows if r["mask_area"] > 0]
        out[name] = {
            "count": len(rows),
            "bbox_area_px": {"mean": round(float(np.mean(box))),
                             "median": round(median(box)),
                             "p5": round(percentile(box, 5)),
                             "p95": round(percentile(box, 95)),
                             "min": round(min(box)), "max": round(max(box))},
            "pct_of_image": {"mean": round(float(np.mean(rel)), 2),
                             "median": round(median(rel), 2),
                             "min": round(min(rel), 3),
                             "max": round(max(rel), 2)},
            "mask_area_px_mean": round(float(np.mean(
                [r["mask_area"] for r in rows]))),
            "mask_fill_ratio_mean": round(float(np.mean(fill)), 3)
            if fill else None,
        }
    return {"split": split or "all", "area_method":
            "bbox = w*h from JSON; mask = shoelace area of the polygons",
            "per_category": out}


def find_small_boxes(data: AuditData, max_relative_area: float = 0.005,
                     category: str | None = None, split: str | None = None,
                     limit: int = 15) -> dict:
    """Flag suspiciously small boxes two ways.

    * absolute rule: box covers less than ``max_relative_area`` of the image;
    * statistical rule: log(relative area) is a low outlier for its class
      (below Q1 - 1.5 * IQR), which adapts to each class's typical size.
    """
    category = _check_category(data, category)
    rows = data.select(category, split)
    thresholds = {}
    for name in {r["category"] for r in rows}:
        logs = np.log([r["rel_area"] for r in rows if r["category"] == name])
        q1, q3 = np.percentile(logs, [25, 75])
        thresholds[name] = float(math.exp(q1 - 1.5 * (q3 - q1)))
    flagged = []
    for r in rows:
        reasons = []
        if r["rel_area"] < max_relative_area:
            reasons.append(f"< {100 * max_relative_area:.2f}% of image")
        if r["rel_area"] < thresholds[r["category"]]:
            reasons.append(f"IQR low outlier for '{r['category']}' "
                           f"(< {100 * thresholds[r['category']]:.3f}%)")
        if reasons:
            item = _ann_brief(r)
            item["reasons"] = reasons
            flagged.append(item)
    flagged.sort(key=lambda x: x["pct_of_image"])
    by_cat = Counter(f["category"] for f in flagged)
    return {
        "checked": len(rows), "flagged": len(flagged),
        "flagged_by_category": dict(by_cat),
        "iqr_threshold_pct_by_category": {
            k: round(100 * v, 4) for k, v in thresholds.items()},
        "smallest": flagged[:limit],
        "interpretation_hint": "tiny boxes with low detector score or low "
                               "mask_box_iou are likely false positives; "
                               "tiny boxes with high score are real but may "
                               "vanish at the 320px training resolution "
                               "(1 output cell = 4px).",
    }


def analyze_class_balance(data: AuditData, split: str | None = None) -> dict:
    """Instance/image counts, imbalance ratio, entropy and loss weights."""
    rows = data.select(None, split)
    names = sorted(data.categories.values())
    inst = Counter(r["category"] for r in rows)
    imgs = {n: len({r["image_id"] for r in rows if r["category"] == n})
            for n in names}
    total = sum(inst.values())
    counts = np.array([inst.get(n, 0) for n in names], dtype=np.float64)
    probs = counts / max(total, 1)
    nz = probs[probs > 0]
    entropy = float(-(nz * np.log(nz)).sum() / math.log(len(names)))
    ratio = float(counts.max() / max(counts.min(), 1))
    inv = total / (len(names) * np.maximum(counts, 1))
    split_shift = None
    if not split and {"train", "val"} <= set(data.split_of.values()):
        dist = {}
        for s in ("train", "val"):
            c = Counter(r["category"] for r in data.select(None, s))
            n = sum(c.values())
            dist[s] = {k: round(c.get(k, 0) / max(n, 1), 4) for k in names}
        tvd = 0.5 * sum(abs(dist["train"][k] - dist["val"][k])
                        for k in names)
        split_shift = {"proportions": dist,
                       "total_variation_distance": round(tvd, 4)}
    verdict = ("severe" if ratio >= 10 else "moderate" if ratio >= 3
               else "mild")
    return {
        "split": split or "all", "total_instances": total,
        "instances_per_class": {n: int(inst.get(n, 0)) for n in names},
        "images_containing_class": imgs,
        "share_pct": {n: round(100 * p, 2)
                      for n, p in zip(names, probs, strict=True)},
        "imbalance_ratio_max_over_min": round(ratio, 2),
        "normalized_entropy": round(entropy, 4),
        "verdict": f"{verdict} imbalance",
        "suggested_loss_weights": {
            "inverse_frequency": {n: round(float(w), 3)
                                  for n, w in zip(names, inv, strict=True)},
            "sqrt_inverse_frequency (used by train.py)": {
                n: round(float(w), 3)
                for n, w in zip(names, np.sqrt(inv) / np.sqrt(inv).mean(),
                                strict=True)},
        },
        "train_val_shift": split_shift,
    }


def detect_annotation_anomalies(data: AuditData, min_score: float = 0.4,
                                min_mask_box_iou: float = 0.6,
                                duplicate_iou: float = 0.85,
                                max_aspect: float = 6.0,
                                examples: int = 5) -> dict:
    """Geometry/consistency checks that indicate bad auto-labels."""
    issues: dict[str, list] = defaultdict(list)
    for r in data.rows:
        x, y, w, h = r["bbox"]
        if r["score"] is not None and r["score"] < min_score:
            issues["low_detector_confidence"].append(r)
        if r["mask_box_iou"] is not None and \
                r["mask_box_iou"] < min_mask_box_iou:
            issues["box_mask_disagreement"].append(r)
        if r["aspect"] > max_aspect:
            issues["extreme_aspect_ratio"].append(r)
        if r["rel_area"] > 0.95:
            issues["near_full_image_box"].append(r)
        if x < 0 or y < 0 or x + w > r["img_w"] + 0.5 or \
                y + h > r["img_h"] + 0.5:
            issues["out_of_bounds"].append(r)
        if r["mask_area"] > 0 and abs(r["mask_area"] - r["stored_area"]) > \
                0.05 * r["mask_area"]:
            issues["stored_area_mismatch"].append(r)
        if r["fill_ratio"] and r["fill_ratio"] < 0.15:
            issues["mask_fills_under_15pct_of_box"].append(r)
    duplicates = []
    for img_id, rows in data.by_image.items():
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                a, b = rows[i], rows[j]
                if a["category"] == b["category"]:
                    iou = iou_xywh(a["bbox"], b["bbox"])
                    if iou > duplicate_iou:
                        duplicates.append({"doc_id": f"image-{img_id:04d}",
                                           "file": a["file_name"],
                                           "category": a["category"],
                                           "ann_ids": [a["ann_id"],
                                                       b["ann_id"]],
                                           "iou": round(iou, 3)})
    empty = [img["file_name"] for img_id, img in data.images.items()
             if img_id not in data.by_image]
    report = {name: {"count": len(rows),
                     "examples": [_ann_brief(r) for r in sorted(
                         rows, key=lambda r: r["score"] or 0)[:examples]]}
              for name, rows in issues.items()}
    report["duplicate_boxes"] = {"count": len(duplicates),
                                 "examples": duplicates[:examples]}
    report["images_without_annotations"] = {"count": len(empty),
                                            "examples": empty[:examples]}
    flagged_ids = {r["ann_id"] for rows in issues.values() for r in rows}
    return {"total_annotations": len(data.rows),
            "annotations_with_any_issue": len(flagged_ids),
            "pct_with_issue": round(100 * len(flagged_ids)
                                    / max(len(data.rows), 1), 2),
            "thresholds": {"min_score": min_score,
                           "min_mask_box_iou": min_mask_box_iou,
                           "duplicate_iou": duplicate_iou,
                           "max_aspect": max_aspect},
            "issues": report}


def summarize_training(data: AuditData, metric: str = "AP50") -> dict:
    """Best epoch, early stopping, generalisation gap and per-class AP."""
    ep = data.epochs
    if not ep:
        return {"error": f"no metrics log at {data.metrics_path}"}
    if metric not in ep[0]:
        raise ValueError(f"unknown metric '{metric}', available: "
                         f"{[k for k in ep[0] if k.startswith('AP')]}")
    best = max(ep, key=lambda r: r[metric])
    last = ep[-1]

    def gap(r):
        return round(r["val_total"] - r["train_total"], 4)

    tail = ep[-min(10, len(ep)):]
    trend = np.polyfit([r["epoch"] for r in tail],
                       [r["val_total"] for r in tail], 1)[0] \
        if len(tail) > 2 else 0.0
    overfit = gap(last) > gap(best) + 0.05 and trend > 0
    return {
        "epochs_run": len(ep),
        "stop_reason": data.summary.get("stop_reason", "unknown"),
        "best_epoch": best["epoch"], f"best_{metric}": best[metric],
        "best_epoch_metrics": {k: v for k, v in best.items()
                               if k.startswith("AP")},
        "final_epoch": last["epoch"], f"final_{metric}": last[metric],
        "loss_at_best": {"train": best["train_total"],
                         "val": best["val_total"], "gap": gap(best)},
        "loss_at_end": {"train": last["train_total"],
                        "val": last["val_total"], "gap": gap(last)},
        "val_loss_slope_last_10_epochs": round(float(trend), 5),
        "lr_range": [min(r["lr"] for r in ep), max(r["lr"] for r in ep)],
        "overfitting_signal": bool(overfit),
        "final_eval_on_best_checkpoint":
            data.summary.get("best_val_metrics"),
    }


# ==========================================================================
# 3. Chunking + retrieval
# ==========================================================================
@dataclass
class Chunk:
    id: str
    type: str
    text: str
    meta: dict = field(default_factory=dict)


def build_chunks(data: AuditData) -> list[Chunk]:
    chunks: list[Chunk] = []
    coco = data.coco
    info = coco.get("info", {})
    split_counts = Counter(data.split_of.values())
    lic_counts = Counter(data.licenses.get(img.get("license"), {}).get(
        "name", "unknown") for img in coco["images"])
    chunks.append(Chunk("overview", "overview", textwrap.dedent(f"""\
        DATASET OVERVIEW. {info.get('description', '')}.
        Images: {len(coco['images'])} (train {split_counts.get('train', 0)},
        val {split_counts.get('val', 0)}). Annotations: {len(data.rows)}.
        Categories: {', '.join(data.categories.values())}.
        Auto-labelled by detector {info.get('detector')} and segmenter
        {info.get('segmenter')} with prompt '{info.get('prompt')}',
        box_threshold {info.get('box_threshold')}, text_threshold
        {info.get('text_threshold')}. Created {info.get('date_created')}.
        Licenses: {dict(lic_counts.most_common())}.""")))

    for name in sorted(data.categories.values()):
        rows = data.select(name)
        if not rows:
            continue
        rel = sorted(100 * r["rel_area"] for r in rows)
        scores = [r["score"] for r in rows if r["score"] is not None]
        small = sorted(rows, key=lambda r: r["rel_area"])[:3]
        chunks.append(Chunk(f"category-{name}", "category", textwrap.dedent(
            f"""\
            CATEGORY PROFILE '{name}'. Instances: {len(rows)} in
            {len({r['image_id'] for r in rows})} images
            (train {len(data.select(name, 'train'))},
            val {len(data.select(name, 'val'))}).
            Box size as % of image: median {median(rel):.2f}, min
            {rel[0]:.3f}, max {rel[-1]:.2f}. Detector score mean
            {np.mean(scores):.3f}, min {min(scores):.3f}. Mean box/mask IoU
            {np.mean([r['mask_box_iou'] or 0 for r in rows]):.3f}.
            Smallest boxes: {', '.join(f"ann {r['ann_id']} in "
                                       f"{r['file_name']} "
                                       f"({100 * r['rel_area']:.3f}%)"
                                       for r in small)}."""),
            {"category": name}))

    for img_id, img in sorted(data.images.items()):
        rows = data.by_image.get(img_id, [])
        lic = data.licenses.get(img.get("license"), {}).get("name", "?")
        lines = [f"IMAGE {img['file_name']} (id {img_id}, "
                 f"{img['width']}x{img['height']}, split "
                 f"{data.split_of.get(img_id, '?')}). Source: "
                 f"{img.get('source_title', '')} in Commons category "
                 f"'{img.get('source_category', '')}', author "
                 f"{img.get('author', '')[:60]}, license {lic}. "
                 f"{len(rows)} annotations"
                 + (":" if rows else " (no objects detected).")]
        for r in rows:
            lines.append(
                f"- ann {r['ann_id']} {r['category']} bbox {r['bbox']} "
                f"area {r['bbox_area']:.0f}px ({100 * r['rel_area']:.2f}% of "
                f"image) score {r['score']} mask_box_iou {r['mask_box_iou']} "
                f"fill {r['fill_ratio']:.2f}")
        chunks.append(Chunk(f"image-{img_id:04d}", "image", "\n".join(lines),
                            {"image_id": img_id,
                             "file_name": img["file_name"]}))

    for start in range(0, len(data.epochs), 5):
        window = data.epochs[start:start + 5]
        lines = [f"TRAINING LOG epochs {window[0]['epoch']}-"
                 f"{window[-1]['epoch']}:"]
        for r in window:
            per_class = ", ".join(f"{k[5:]} {v:.3f}" for k, v in r.items()
                                  if k.startswith("AP50_"))
            lines.append(
                f"- epoch {r['epoch']}: train loss {r['train_total']:.3f} "
                f"(heatmap {r['train_heatmap']:.3f}, giou "
                f"{r['train_giou']:.3f}), val loss {r['val_total']:.3f}, "
                f"AP50 {r['AP50']:.3f}, AP {r['AP']:.3f}, lr {r['lr']:.2e}"
                f"{', NEW BEST' if r.get('is_best') else ''}; per-class "
                f"AP50: {per_class}")
        chunks.append(Chunk(f"epochs-{window[0]['epoch']:03d}", "training",
                            "\n".join(lines)))
    if data.summary:
        chunks.append(Chunk("training-summary", "training",
                            "TRAINING SUMMARY: " + json.dumps(data.summary)))
    return chunks


TOKEN_RE = re.compile(r"[a-z0-9_]+(?:\.[a-z0-9]+)?")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(d)) for d in docs]
        self.lengths = np.array([sum(d.values()) for d in self.docs], float)
        self.avg = float(self.lengths.mean()) if len(self.docs) else 1.0
        df = Counter(t for d in self.docs for t in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5))
                    for t, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.docs))
        for t in set(tokenize(query)):
            idf = self.idf.get(t)
            if idf is None:
                continue
            tf = np.array([d.get(t, 0) for d in self.docs], float)
            denom = tf + self.k1 * (1 - self.b + self.b * self.lengths
                                    / self.avg)
            out += idf * tf * (self.k1 + 1) / np.maximum(denom, 1e-9)
        return out


class HashingEmbedder:
    """Offline fallback: signed hashing-trick TF vectors (no model needed)."""

    name = "hashing-1024"

    def __init__(self, dim: int = 1024):
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, np.float32)
        for tok, cnt in Counter(tokenize(text)).items():
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += (1 if (h >> 64) & 1 else -1) * (
                1 + math.log(cnt))
        return v

    def embed(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts])


class OpenAIEmbedder:
    """Embeddings through any OpenAI-compatible endpoint (Ollama default)."""

    def __init__(self, client, model: str):
        self.client = client
        self.model = model
        self.name = model
        # nomic-embed-text was trained with task prefixes
        self.prefix = ("search_query: ", "search_document: ") \
            if "nomic" in model else ("", "")

    def embed(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        prefix = self.prefix[0] if is_query else self.prefix[1]
        vecs = []
        for i in range(0, len(texts), 32):
            batch = [prefix + t[:6000] for t in texts[i:i + 32]]
            resp = self.client.embeddings.create(model=self.model,
                                                 input=batch)
            vecs += [d.embedding for d in resp.data]
        return np.asarray(vecs, dtype=np.float32)


class VectorStore:
    """Cosine-similarity store persisted as .npz + .json, keyed by a
    fingerprint of the source files, chunker version and embedder."""

    def __init__(self, chunks: list[Chunk], vectors: np.ndarray):
        self.chunks = chunks
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        self.vectors = vectors / np.maximum(norms, 1e-12)

    @classmethod
    def build_or_load(cls, chunks: list[Chunk], embedder, fingerprint: str,
                      rebuild: bool = False) -> VectorStore:
        key = f"{fingerprint}-{re.sub(r'[^a-z0-9]+', '_', embedder.name)}"
        npz, meta = INDEX_DIR / f"{key}.npz", INDEX_DIR / f"{key}.json"
        if npz.exists() and meta.exists() and not rebuild:
            ids = json.loads(meta.read_text())["ids"]
            if ids == [c.id for c in chunks]:
                LOG.info("vector store loaded from cache (%s)", npz.name)
                return cls(chunks, np.load(npz)["vectors"])
        t0 = time.time()
        vectors = embedder.embed([c.text for c in chunks])
        INDEX_DIR.mkdir(exist_ok=True)
        np.savez_compressed(npz, vectors=vectors)
        meta.write_text(json.dumps({"ids": [c.id for c in chunks],
                                    "embedder": embedder.name}))
        LOG.info("embedded %d chunks with %s in %.1fs (dim %d)", len(chunks),
                 embedder.name, time.time() - t0, vectors.shape[1])
        return cls(chunks, vectors)

    def scores(self, query_vec: np.ndarray) -> np.ndarray:
        q = query_vec / max(np.linalg.norm(query_vec), 1e-12)
        return self.vectors @ q


class HybridRetriever:
    """Dense + BM25 rankings fused with Reciprocal Rank Fusion (k=60)."""

    def __init__(self, store: VectorStore, embedder, rrf_k: int = 60):
        self.store = store
        self.embedder = embedder
        self.bm25 = BM25([c.text for c in store.chunks])
        self.rrf_k = rrf_k

    def search(self, query: str, top_k: int = 6,
               doc_type: str | None = None) -> list[tuple[Chunk, float]]:
        dense = self.store.scores(self.embedder.embed([query], True)[0])
        sparse = self.bm25.scores(query)
        fused = np.zeros(len(self.store.chunks))
        for ranking in (np.argsort(-dense), np.argsort(-sparse)):
            for rank, idx in enumerate(ranking):
                fused[idx] += 1.0 / (self.rrf_k + rank + 1)
        order = np.argsort(-fused)
        hits = [(self.store.chunks[i], float(fused[i])) for i in order
                if doc_type is None or self.store.chunks[i].type == doc_type]
        return hits[:top_k]


# ==========================================================================
# 4. Tool registry (schemas the LLM sees + dispatch)
# ==========================================================================
CATEGORY_PARAM = {"type": "string",
                  "description": "optional class filter, e.g. 'robotic_arm'"}
SPLIT_PARAM = {"type": "string", "enum": ["train", "val"],
               "description": "optional split filter"}

TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "compute_area_statistics",
        "description": "Parse the COCO JSON and compute bounding-box and "
                       "segmentation-mask AREA statistics (pixels and % of "
                       "image) per category.",
        "parameters": {"type": "object", "properties": {
            "category": CATEGORY_PARAM, "split": SPLIT_PARAM}}}},
    {"type": "function", "function": {
        "name": "find_small_boxes",
        "description": "Find suspiciously small bounding boxes using an "
                       "absolute area rule and a per-class IQR outlier rule. "
                       "Returns the smallest offenders with scores.",
        "parameters": {"type": "object", "properties": {
            "max_relative_area": {"type": "number", "description":
                                  "fraction of image area, default 0.005"},
            "category": CATEGORY_PARAM, "split": SPLIT_PARAM,
            "limit": {"type": "integer",
                      "description": "max rows, default 15"}}}}},
    {"type": "function", "function": {
        "name": "analyze_class_balance",
        "description": "Class distribution: instance and image counts, "
                       "imbalance ratio, normalized entropy, suggested loss "
                       "weights and train/val distribution shift.",
        "parameters": {"type": "object", "properties": {
            "split": SPLIT_PARAM}}}},
    {"type": "function", "function": {
        "name": "detect_annotation_anomalies",
        "description": "Audit label quality: low detector confidence, "
                       "box/mask disagreement, duplicate boxes, extreme "
                       "aspect ratios, out-of-bounds boxes, area mismatches "
                       "and images without annotations.",
        "parameters": {"type": "object", "properties": {
            "min_score": {"type": "number"},
            "min_mask_box_iou": {"type": "number"},
            "duplicate_iou": {"type": "number"}}}}},
    {"type": "function", "function": {
        "name": "summarize_training",
        "description": "Analyse the training metrics log: best epoch, early "
                       "stopping, train/val loss gap, overfitting signal and "
                       "per-class AP.",
        "parameters": {"type": "object", "properties": {
            "metric": {"type": "string", "description":
                       "AP50 (default), AP, AP75 or AP50_<class>"}}}}},
    {"type": "function", "function": {
        "name": "search_knowledge_base",
        "description": "Retrieve more chunks (image records, category "
                       "profiles, training-log windows) from the vector "
                       "store for a natural-language query.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"},
            "doc_type": {"type": "string", "enum": [
                "image", "category", "training", "overview"]},
            "top_k": {"type": "integer"}}, "required": ["query"]}}},
]


class ToolRegistry:
    def __init__(self, data: AuditData, retriever: HybridRetriever):
        self.data = data
        self.retriever = retriever
        self.retrieved_ids: set[str] = set()
        self.functions = {
            "compute_area_statistics": compute_area_statistics,
            "find_small_boxes": find_small_boxes,
            "analyze_class_balance": analyze_class_balance,
            "detect_annotation_anomalies": detect_annotation_anomalies,
            "summarize_training": summarize_training,
        }

    def search_knowledge_base(self, query: str, doc_type: str | None = None,
                              top_k: int = 5) -> dict:
        hits = self.retriever.search(query, min(int(top_k), 10), doc_type)
        self.retrieved_ids.update(c.id for c, _ in hits)
        return {"results": [{"doc_id": c.id, "type": c.type,
                             "text": c.text[:1200]} for c, _ in hits]}

    def call(self, name: str, arguments: dict) -> dict:
        arguments = {k: v for k, v in (arguments or {}).items()
                     if v not in (None, "")}
        try:
            if name == "search_knowledge_base":
                return self.search_knowledge_base(**arguments)
            if name not in self.functions:
                return {"error": f"unknown tool '{name}'"}
            fn = self.functions[name]
            # small models sometimes add parameters a tool does not take
            accepted = set(inspect.signature(fn).parameters) - {"data"}
            dropped = sorted(set(arguments) - accepted)
            result = fn(self.data, **{k: v for k, v in arguments.items()
                                      if k in accepted})
            if dropped:
                result["ignored_arguments"] = dropped
            return result
        except (TypeError, ValueError) as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}


# ==========================================================================
# 5. Agent loop
# ==========================================================================
SYSTEM_PROMPT = """You are a meticulous computer-vision DATA AUDITOR.
You audit an auto-labelled COCO dataset of industrial robot arms (classes:
robotic_arm, gripper, person) and the training log of a detector trained on
it.

Rules:
1. Never compute or guess statistics yourself, and never take them from the
   context alone. CALL THE MATCHING TOOL first and report its numbers exactly:
   - box/mask sizes or areas            -> compute_area_statistics
   - tiny / suspiciously small boxes    -> find_small_boxes
   - class imbalance, distribution,
     split shift, loss weights          -> analyze_class_balance
   - label quality, duplicates, errors  -> detect_annotation_anomalies
   - overfitting, best epoch, early
     stopping, AP, per-class accuracy   -> summarize_training
2. Use the retrieved context for specific images, sources, licenses and
   epochs. Call search_knowledge_base if the context is not enough.
3. Cite every factual sentence: [doc:<doc_id>] for retrieved chunks and
   [tool:<tool_name>] for tool results (doc_id values inside tool results
   may be cited as [doc:<doc_id>]). Only cite ids you actually saw, one id
   per bracket.
4. Answer in this shape: **Finding** (1-2 sentences), **Evidence** (bullets
   with numbers + citations), **Recommendation** (concrete next action).
5. Be concise (under 220 words). If data is missing, say so."""


# Keyword hints used ONLY to nudge the model when it skipped a needed tool;
# the model still decides on and issues the call itself.
ROUTING_HINTS = (
    (("overfit", "early stop", "epoch", "learning rate", "ap50", "worst at",
      "best at", "training"), "summarize_training"),
    (("imbalance", "balanced", "distribution", "loss weight"),
     "analyze_class_balance"),
    (("small", "tiny"), "find_small_boxes"),
    (("area", "how big", "box size"), "compute_area_statistics"),
    (("quality", "anomal", "duplicate", "health"),
     "detect_annotation_anomalies"),
)


def suggest_tool(question: str) -> str | None:
    q = question.lower()
    for keywords, tool in ROUTING_HINTS:
        if any(k in q for k in keywords):
            return tool
    return None


@dataclass
class AuditTurn:
    question: str
    answer: str
    tool_calls: list[dict]
    retrieved: list[str]
    grounding: dict
    seconds: float


class AuditorAgent:
    def __init__(self, client, model: str, tools: ToolRegistry,
                 retriever: HybridRetriever, top_k: int = 6,
                 max_steps: int = 6, temperature: float = 0.0):
        self.client = client
        self.model = model
        self.tools = tools
        self.retriever = retriever
        self.top_k = top_k
        self.max_steps = max_steps
        self.temperature = temperature

    def _context(self, question: str) -> tuple[str, list[str]]:
        hits = self.retriever.search(question, self.top_k)
        ids = [c.id for c, _ in hits]
        blocks = [f"[doc:{c.id}] ({c.type})\n{c.text[:1500]}"
                  for c, _ in hits]
        return "\n\n".join(blocks), ids

    def _chat(self, messages: list[dict], allow_tools: bool = True,
              force_tool: str | None = None):
        kwargs = {"model": self.model, "messages": messages,
                  "temperature": self.temperature}
        if allow_tools:
            choice = ({"type": "function", "function": {"name": force_tool}}
                      if force_tool else "auto")
            kwargs.update(tools=TOOL_SCHEMAS, tool_choice=choice)
        return self.client.chat.completions.create(**kwargs).choices[0]\
            .message

    @staticmethod
    def _text_tool_call(content: str) -> dict | None:
        """Some small models print the call as JSON instead of using the
        tool-call channel; accept that form too."""
        match = re.search(r"\{.*\}", content or "", re.S)
        if not match:
            return None
        try:
            obj = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
        name = obj.get("name")
        if name in {s["function"]["name"] for s in TOOL_SCHEMAS}:
            return {"name": name, "arguments": obj.get("arguments")
                    or obj.get("parameters") or {}}
        return None

    def ask(self, question: str) -> AuditTurn:
        t0 = time.time()
        self.tools.retrieved_ids = set()
        context, retrieved = self._context(question)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Question: {question}\n\n"
             f"Retrieved context:\n{context}"},
        ]
        trace: list[dict] = []
        answer = ""
        force: str | None = None
        for step in range(self.max_steps):
            msg = self._chat(messages, allow_tools=True, force_tool=force)
            force = None
            calls = [{"id": c.id, "name": c.function.name,
                      "arguments": c.function.arguments}
                     for c in (msg.tool_calls or [])]
            if not calls:
                fallback = self._text_tool_call(msg.content)
                if fallback and step == 0:
                    calls = [{"id": "call_text_0", "name": fallback["name"],
                              "arguments": json.dumps(
                                  fallback["arguments"])}]
            hint = suggest_tool(question)
            if not calls and not trace and step == 0 and hint:
                # self-check: a statistical question answered without tools
                LOG.info("no tool used - nudging model towards %s", hint)
                messages.append({"role": "assistant",
                                 "content": msg.content or ""})
                messages.append({"role": "user", "content":
                                 f"Before answering, call the `{hint}` tool "
                                 "and base every number on its result."})
                force = hint
                continue
            if not calls:
                answer = msg.content or ""
                break
            tool_calls = [{"id": c["id"], "type": "function",
                           "function": {"name": c["name"],
                                        "arguments": c["arguments"] or "{}"}}
                          for c in calls]
            messages.append({"role": "assistant",
                             "content": msg.content or "",
                             "tool_calls": tool_calls})
            for call in calls:
                try:
                    args = json.loads(call["arguments"] or "{}")
                except json.JSONDecodeError:
                    args = {}
                result = self.tools.call(call["name"], args)
                payload = json.dumps(result, default=str)
                trace.append({"step": step, "tool": call["name"],
                              "arguments": args,
                              "result_preview": payload[:600]})
                LOG.info("tool call -> %s(%s)", call["name"],
                         json.dumps(args))
                # images referenced by a tool result become citable docs
                self.tools.retrieved_ids.update(
                    re.findall(r'"doc_id": "([^"]+)"', payload[:8000]))
                messages.append({"role": "tool", "tool_call_id": call["id"],
                                 "content": payload[:8000]})
        else:
            messages.append({"role": "user", "content":
                             "Tool budget exhausted. Answer now using the "
                             "tool results above, with citations."})
            answer = self._chat(messages, allow_tools=False).content or ""
        all_retrieved = retrieved + sorted(self.tools.retrieved_ids)
        grounding = check_grounding(answer, all_retrieved,
                                    [t["tool"] for t in trace])
        return AuditTurn(question, answer.strip(), trace, all_retrieved,
                         grounding, round(time.time() - t0, 1))


CITE_RE = re.compile(r"\[(doc|tool):\s*([^\]]+?)\]")


def check_grounding(answer: str, retrieved: list[str],
                    tools_called: list[str]) -> dict:
    """Verify that every citation refers to something the agent saw."""
    cites = []
    for kind, raw in CITE_RE.findall(answer):
        cites += [(kind, c.strip()) for c in raw.split(",")]
    # a tool cited with the wrong prefix ([doc:find_small_boxes]) still
    # refers to a real tool call
    valid = [c for c in cites if (c[0] == "doc" and c[1] in retrieved)
             or (c[1] in tools_called)]
    invalid = sorted({f"{k}:{v}" for k, v in cites} -
                     {f"{k}:{v}" for k, v in valid})
    return {"citations": len(cites), "valid": len(valid),
            "invalid": invalid,
            "grounded": bool(cites) and not invalid}


# ==========================================================================
# 6. Demo + CLI
# ==========================================================================
DEMO_QUERIES = [
    ("Are there suspiciously small bounding boxes in the dataset? List the "
     "worst offenders and say whether they look like labelling errors.",
     ["find_small_boxes"]),
    ("Is the dataset class-imbalanced, and does the train/val split keep "
     "the same class distribution? What loss weights would you use?",
     ["analyze_class_balance"]),
    ("What is the typical bounding-box area of each class, and how much of "
     "each box is actually covered by the object mask?",
     ["compute_area_statistics"]),
    ("Give me a label-quality health check: low-confidence labels, box/mask "
     "disagreement, duplicates and empty images.",
     ["detect_annotation_anomalies"]),
    ("Did the model overfit? When did early stopping trigger and which "
     "class is the detector worst at?",
     ["summarize_training"]),
    ("Which Commons source and license does image robot_0007.jpg come from, "
     "and what objects were annotated in it?",
     []),
]


def render_markdown(turns: list[AuditTurn], model: str,
                    embedder: str) -> str:
    out = [f"# Auditor demo run\n\nmodel `{model}` | embedder `{embedder}` | "
           f"{time.strftime('%Y-%m-%d %H:%M')}\n"]
    for i, t in enumerate(turns, 1):
        out.append(f"## Q{i}. {t.question}\n")
        out.append(f"*retrieved:* {', '.join(t.retrieved[:8])}  ")
        for call in t.tool_calls:
            out.append(f"*tool call:* `{call['tool']}"
                       f"({json.dumps(call['arguments'])})`  ")
        g = t.grounding
        out.append(f"*grounding:* {g['valid']}/{g['citations']} citations "
                   f"valid{'' if not g['invalid'] else ' - invalid: '}"
                   f"{', '.join(g['invalid'])} | {t.seconds}s\n")
        out.append(t.answer + "\n")
    return "\n".join(out)


def build_system(args) -> tuple[AuditorAgent, ToolRegistry, str]:
    from openai import OpenAI
    data = AuditData(Path(args.coco), Path(args.metrics), Path(args.summary))
    chunks = build_chunks(data)
    client = OpenAI(base_url=args.base_url, api_key=args.api_key)
    embedder = (HashingEmbedder() if args.embedder == "hash"
                else OpenAIEmbedder(client, args.embed_model))
    store = VectorStore.build_or_load(chunks, embedder, data.fingerprint(),
                                      args.rebuild_index)
    retriever = HybridRetriever(store, embedder)
    tools = ToolRegistry(data, retriever)
    LOG.info("ingested %d annotations, %d images, %d epochs -> %d chunks",
             len(data.rows), len(data.images), len(data.epochs), len(chunks))
    agent = AuditorAgent(client, args.model, tools, retriever)
    return agent, tools, embedder.name


def print_turn(turn: AuditTurn) -> None:
    bar = "=" * 78
    print(f"\n{bar}\nQ: {turn.question}\n{bar}")
    print("retrieved:", ", ".join(turn.retrieved[:8]))
    for call in turn.tool_calls:
        print(f"tool call  -> {call['tool']}({json.dumps(call['arguments'])})")
        print(f"   result  <- {call['result_preview'][:300]}...")
    print(f"\n{turn.answer}\n")
    g = turn.grounding
    print(f"[grounding] {g['valid']}/{g['citations']} citations valid"
          f"{' | invalid: ' + ', '.join(g['invalid']) if g['invalid'] else ''}"
          f" | {turn.seconds}s")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Agentic RAG dataset auditor")
    p.add_argument("--coco", default=str(DEFAULT_COCO))
    p.add_argument("--metrics", default=str(DEFAULT_METRICS))
    p.add_argument("--summary", default=str(DEFAULT_SUMMARY))
    p.add_argument("--base-url", default=os.getenv(
        "AUDITOR_BASE_URL", "http://localhost:11434/v1"))
    p.add_argument("--api-key", default=os.getenv("AUDITOR_API_KEY",
                                                  "ollama"))
    p.add_argument("--model", default=os.getenv("AUDITOR_MODEL",
                                                "qwen2.5:7b"))
    p.add_argument("--embed-model", default=os.getenv(
        "AUDITOR_EMBED_MODEL", "nomic-embed-text"))
    p.add_argument("--embedder", choices=["api", "hash"], default="api")
    p.add_argument("--rebuild-index", action="store_true")
    p.add_argument("--demo", action="store_true")
    p.add_argument("--query")
    p.add_argument("--interactive", action="store_true")
    p.add_argument("--tool", help="call one tool directly (no LLM)")
    p.add_argument("--args", default="{}", help="JSON args for --tool")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)-7s | %(message)s",
                        datefmt="%H:%M:%S")

    if args.tool:
        data = AuditData(Path(args.coco), Path(args.metrics),
                         Path(args.summary))
        if args.tool == "search_knowledge_base":
            args.embedder = "hash"
            _, tools, _ = build_system(args)
            print(json.dumps(tools.call(args.tool, json.loads(args.args)),
                             indent=1))
            return 0
        fn = ToolRegistry(data, None).functions[args.tool]  # type: ignore
        print(json.dumps(fn(data, **json.loads(args.args)), indent=1))
        return 0

    agent, _, embedder_name = build_system(args)
    if args.demo:
        turns = []
        for question, _expected in DEMO_QUERIES:
            turn = agent.ask(question)
            print_turn(turn)
            turns.append(turn)
        Path("outputs").mkdir(exist_ok=True)
        Path("outputs/audit_demo.md").write_text(
            render_markdown(turns, args.model, embedder_name),
            encoding="utf-8")
        with open("outputs/audit_demo.jsonl", "w", encoding="utf-8") as fh:
            for t in turns:
                fh.write(json.dumps(t.__dict__, default=str) + "\n")
        print("\nTOOL-CALL SCENARIOS")
        for (question, expected), turn in zip(DEMO_QUERIES, turns,
                                              strict=True):
            called = [c["tool"] for c in turn.tool_calls]
            ok = all(e in called for e in expected)
            print(f"  [{'OK ' if ok else 'MISS'}] {question[:60]:<60} -> "
                  f"{', '.join(called) or 'retrieval only'}")
        print("transcript: outputs/audit_demo.md")
    elif args.query:
        print_turn(agent.ask(args.query))
    else:
        print("Auditor ready - ask about the dataset (empty line quits).")
        while True:
            try:
                question = input("\naudit> ").strip()
            except EOFError:
                break
            if not question:
                break
            print_turn(agent.ask(question))
    return 0


if __name__ == "__main__":
    sys.exit(main())
