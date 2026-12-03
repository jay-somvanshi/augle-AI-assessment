"""Phase 1: automated collection and zero-shot annotation.

Pipeline (each stage can be run on its own, all of them are idempotent):

    scrape    Playwright crawls Wikimedia Commons category trees for industrial
              robot arms, keeps only high-resolution photos (min side
              >= 1000px),
              downloads them through the browser context and removes exact and
              near duplicates (SHA-1 + 64-bit dHash).
    annotate  Grounding DINO (open-vocabulary detector) proposes boxes from a
              text prompt, SAM turns every box into a segmentation mask. Boxes
              are refined to the tight extent of their mask when both models
              agree, and every annotation keeps its provenance (detector score,
              mask quality, box/mask agreement).
    split     Stratified, seeded image-level train/val split.
    validate  Strict COCO schema + geometry validation, then a pycocotools
              round-trip. Phase 2 refuses to start if this fails.
    preview   Contact sheet of annotated samples for the README.

Usage:
    python collect_and_annotate.py all --target 200
    python collect_and_annotate.py validate
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import logging
import random
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, unquote

import cv2
import numpy as np

LOG = logging.getLogger("collect")

USER_AGENT = (
    "augle-intern-dataset-builder/1.0 (educational dataset research; "
    "polite crawler, 1 req/s)"
)
COMMONS = "https://commons.wikimedia.org"
SEED_CATEGORIES = (
    "Industrial_robots",
    "Robotic_arms",
    "Welding_robots",
    "KUKA_robots",
    "ABB_robots",
    "Fanuc_robots",
    "People_with_industrial_robots",
    "Collaborative_robots",
)
# Sub-categories that are robots but not arms, or not photos of hardware.
EXCLUDED_CATEGORY_WORDS = (
    "automated guided", "agv", "teach pendant", "robologix", "smt placement",
    "hilare", "squirel", "mobile robot", "software", "logos", "diagrams",
    "drawings", "videos", "animations", "by country", "icons",
)

# File titles that are almost never photos of industrial arms.
EXCLUDED_TITLE_WORDS = (
    "unitree", "humanoid", "drone", "logo", "diagram", "schematic", "map",
    "lego", "toy", "icon", "chart", "screenshot", "patent", "poster",
)

# Class name -> phrase given to the open-vocabulary detector.
CLASSES = {
    "robotic_arm": "robotic arm",
    "gripper": "robot gripper",
    "person": "person",
}

DATA_DIR = Path("data")
IMAGE_DIR = DATA_DIR / "images"
ANN_DIR = DATA_DIR / "annotations"
MANIFEST = DATA_DIR / "manifest.json"
ALL_JSON = ANN_DIR / "instances_all.json"


@dataclass
class ScrapeConfig:
    target: int = 200
    min_side: int = 1000
    download_width: int = 1600
    max_depth: int = 2
    max_category_pages: int = 60
    dhash_max_distance: int = 6
    browser_channel: str | None = "msedge"
    seed_categories: tuple[str, ...] = SEED_CATEGORIES
    request_delay_s: float = 0.6


@dataclass
class AnnotateConfig:
    detector: str = "IDEA-Research/grounding-dino-tiny"
    segmenter: str = "facebook/sam-vit-base"
    box_threshold: float = 0.35
    text_threshold: float = 0.25
    nms_iou: float = 0.5
    max_per_image: int = 20
    min_box_side: float = 4.0
    refine_iou: float = 0.7
    classes: dict[str, str] = field(default_factory=lambda: dict(CLASSES))


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def read_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, ensure_ascii=False)
    tmp.replace(path)


def dhash(image_bgr: np.ndarray, hash_size: int = 8) -> int:
    """64-bit difference hash: robust to resizing and recompression."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (hash_size + 1, hash_size),
                       interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def box_iou_xywh(a: list[float], b: list[float]) -> float:
    ax2, ay2 = a[0] + a[2], a[1] + a[3]
    bx2, by2 = b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def strip_html(text: str) -> str:
    import re
    return re.sub(r"<[^>]+>", "", text or "").strip()


# --------------------------------------------------------------------------
# Stage 1: scrape with Playwright
# --------------------------------------------------------------------------
def _category_url(name: str) -> str:
    return f"{COMMONS}/wiki/Category:{quote(name)}"


def _is_excluded(category: str) -> bool:
    low = category.lower().replace("_", " ")
    return any(word in low for word in EXCLUDED_CATEGORY_WORDS)


def crawl_category_tree(page, cfg: ScrapeConfig) -> list[dict]:
    """BFS over Commons categories, reading the gallery DOM of each page.

    Returns candidate files with their original resolution parsed from the
    gallery caption ("4,000 × 3,000; 2.1 MB").
    """
    queue = [(c, 0) for c in cfg.seed_categories]
    seen_categories: set[str] = set()
    candidates: dict[str, dict] = {}
    pages_visited = 0

    while queue and pages_visited < cfg.max_category_pages:
        category, depth = queue.pop(0)
        if category in seen_categories or _is_excluded(category):
            continue
        seen_categories.add(category)
        url = _category_url(category)
        while url and pages_visited < cfg.max_category_pages:
            pages_visited += 1
            try:
                page.goto(url, wait_until="domcontentloaded", timeout=45000)
            except Exception as exc:  # noqa: BLE001 - network is flaky
                LOG.warning("skip %s (%s)", url, exc)
                break
            time.sleep(cfg.request_delay_s)
            data = page.evaluate(
                """() => {
                const files = [...document.querySelectorAll(
                    '#mw-category-media li.gallerybox')].map(li => {
                    const a = li.querySelector('a.galleryfilename')
                        || li.querySelector('.gallerytext a');
                    const txt = (li.querySelector('.gallerytext')
                        || {}).innerText || '';
                    return {href: a ? a.getAttribute('href') : null,
                            title: a ? a.getAttribute('title') : null,
                            caption: txt};
                });
                const subs = [...document.querySelectorAll(
                    '#mw-subcategories a')].map(a => a.getAttribute('href'))
                    .filter(h => h && h.includes('/wiki/Category:'));
                const next = [...document.querySelectorAll(
                    '#mw-category-media a')].find(
                    a => a.innerText.trim() === 'next page');
                return {files, subs,
                        next: next ? next.getAttribute('href') : null};
            }"""
            )
            for item in data["files"]:
                parsed = _parse_gallery_item(item)
                if parsed and parsed["title"] not in candidates:
                    parsed["category"] = category
                    candidates[parsed["title"]] = parsed
            if depth < cfg.max_depth:
                for href in data["subs"]:
                    sub = unquote(href.split("Category:", 1)[1])
                    if sub not in seen_categories:
                        queue.append((sub, depth + 1))
            url = COMMONS + data["next"] if data["next"] else None
        LOG.info("category %-45s depth=%d candidates=%d",
                 category[:45], depth, len(candidates))
    return list(candidates.values())


def _parse_gallery_item(item: dict) -> dict | None:
    import re
    title = item.get("title")
    if not title or not title.startswith("File:"):
        return None
    if not title.lower().endswith((".jpg", ".jpeg", ".png")):
        return None
    if any(word in title.lower() for word in EXCLUDED_TITLE_WORDS):
        return None
    m = re.search(r"([\d,]+)\s*[×x]\s*([\d,]+)", item.get("caption", ""))
    if not m:
        return None
    width = int(m.group(1).replace(",", ""))
    height = int(m.group(2).replace(",", ""))
    return {"title": title, "orig_width": width, "orig_height": height}


def fetch_file_metadata(request, titles: list[str]) -> dict[str, dict]:
    """Batch-fetch download URL, SHA-1 and license via the Commons API.

    Uses the Playwright request context so all traffic shares one session.
    """
    out: dict[str, dict] = {}
    for start in range(0, len(titles), 40):
        batch = titles[start:start + 40]
        params = {
            "action": "query", "format": "json", "prop": "imageinfo",
            "titles": "|".join(batch),
            "iiprop": "url|size|mime|sha1|extmetadata",
            "iiurlwidth": "1600",
            "iiextmetadatafilter":
                "LicenseShortName|LicenseUrl|Artist|DateTimeOriginal",
        }
        data = None
        for attempt in range(3):
            resp = request.get(
                f"{COMMONS}/w/api.php", params=params, timeout=30000)
            retryable_status = resp.status == 429 or resp.status >= 500
            if not resp.ok and not retryable_status:
                body = resp.body().decode("utf-8", errors="replace")[:200]
                raise RuntimeError(
                    f"Commons API request failed (HTTP {resp.status}): "
                    f"{body or '<empty response>'}")
            if retryable_status:
                if attempt == 2:
                    body = resp.body().decode("utf-8", errors="replace")[:200]
                    raise RuntimeError(
                        "Commons API request failed after 3 attempts "
                        f"(HTTP {resp.status}): {body or '<empty response>'}")
                LOG.warning("Commons API returned HTTP %d; retrying",
                            resp.status)
                time.sleep(2 ** attempt)
                continue
            try:
                data = resp.json()
            except json.JSONDecodeError as exc:
                if attempt == 2:
                    body = resp.body().decode("utf-8", errors="replace")[:200]
                    raise RuntimeError(
                        "Commons API returned invalid JSON after 3 attempts "
                        f"(HTTP {resp.status}): {body or '<empty response>'}"
                    ) from exc
                LOG.warning("Commons API returned invalid JSON; retrying")
                time.sleep(2 ** attempt)
                continue
            break
        if not isinstance(data, dict) or not isinstance(
                data.get("query"), dict):
            raise RuntimeError(f"Unexpected Commons API response: {data!r}")
        pages = data["query"].get("pages")
        if not isinstance(pages, dict):
            raise RuntimeError(
                f"Commons API response has no page data: {data!r}")
        for page in pages.values():
            info = (page.get("imageinfo") or [None])[0]
            if not info:
                continue
            meta = info.get("extmetadata", {})
            out[page["title"]] = {
                "thumb_url": info.get("thumburl") or info["url"],
                "page_url": info.get("descriptionurl"),
                "sha1": info.get("sha1"),
                "mime": info.get("mime"),
                "license": meta.get("LicenseShortName", {}).get("value", ""),
                "license_url": meta.get("LicenseUrl", {}).get("value", ""),
                "author": strip_html(meta.get("Artist", {}).get("value", "")),
                "date": strip_html(
                    meta.get("DateTimeOriginal", {}).get("value", "")),
            }
        time.sleep(0.5)
    return out


def restore_from_manifest(manifest: list[dict], cfg: ScrapeConfig) -> None:
    """Re-download images listed in a committed manifest.json.

    Commons categories change over time; the manifest pins the exact files,
    so a fresh clone reproduces the identical dataset.
    """
    from playwright.sync_api import sync_playwright
    missing = [m for m in manifest
               if not (IMAGE_DIR / m["file_name"]).exists()]
    if not missing:
        return
    LOG.info("restoring %d images from manifest", len(missing))
    with sync_playwright() as pw:
        request = pw.request.new_context(extra_http_headers={
            "User-Agent": USER_AGENT})
        for rec in missing:
            resp = request.get(rec["thumb_url"], timeout=60000)
            img = cv2.imdecode(np.frombuffer(resp.body(), np.uint8),
                               cv2.IMREAD_COLOR) if resp.ok else None
            if img is None or img.shape[:2] != (rec["height"], rec["width"]):
                LOG.warning("could not restore %s exactly", rec["file_name"])
                continue
            cv2.imwrite(str(IMAGE_DIR / rec["file_name"]), img,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            time.sleep(cfg.request_delay_s)
        request.dispose()


def scrape(cfg: ScrapeConfig) -> list[dict]:
    from playwright.sync_api import sync_playwright

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    manifest = read_json(MANIFEST) if MANIFEST.exists() else []
    if len(manifest) >= cfg.target:
        LOG.info("manifest already has %d images, skipping crawl",
                 len(manifest))
        restore_from_manifest(manifest, cfg)
        return manifest

    known_sha1 = {m["sha1"] for m in manifest}
    known_hash = [int(m["dhash"], 16) for m in manifest]
    rejected = {"low_res": 0, "duplicate": 0, "near_duplicate": 0,
                "decode_error": 0, "not_photo": 0}

    with sync_playwright() as pw:
        launch_kwargs = {"headless": True}
        if cfg.browser_channel:
            launch_kwargs["channel"] = cfg.browser_channel
        try:
            browser = pw.chromium.launch(**launch_kwargs)
        except Exception:  # noqa: BLE001 - channel not installed
            LOG.warning("channel %s unavailable, using bundled chromium",
                        cfg.browser_channel)
            browser = pw.chromium.launch(headless=True)
        context = browser.new_context(user_agent=USER_AGENT)
        page = context.new_page()

        candidates = crawl_category_tree(page, cfg)
        LOG.info("crawl done: %d candidate files", len(candidates))
        hires = [c for c in candidates
                 if min(c["orig_width"], c["orig_height"]) >= cfg.min_side]
        rejected["low_res"] = len(candidates) - len(hires)
        random.Random(0).shuffle(hires)  # mix categories, deterministic

        meta = fetch_file_metadata(context.request,
                                   [c["title"] for c in hires])
        for cand in hires:
            if len(manifest) >= cfg.target:
                break
            info = meta.get(cand["title"])
            if not info or info["mime"] not in ("image/jpeg", "image/png"):
                rejected["not_photo"] += 1
                continue
            if info["sha1"] in known_sha1:
                rejected["duplicate"] += 1
                continue
            resp = context.request.get(info["thumb_url"], timeout=60000)
            time.sleep(cfg.request_delay_s)
            if not resp.ok:
                continue
            buf = np.frombuffer(resp.body(), dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if img is None:
                rejected["decode_error"] += 1
                continue
            h = dhash(img)
            if any(hamming(h, k) <= cfg.dhash_max_distance
                   for k in known_hash):
                rejected["near_duplicate"] += 1
                continue
            idx = len(manifest) + 1
            file_name = f"robot_{idx:04d}.jpg"
            # Re-encode: stored pixels == what every later stage decodes.
            cv2.imwrite(str(IMAGE_DIR / file_name), img,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            manifest.append({
                "id": idx, "file_name": file_name,
                "width": int(img.shape[1]), "height": int(img.shape[0]),
                "orig_width": cand["orig_width"],
                "orig_height": cand["orig_height"],
                "title": cand["title"], "category": cand["category"],
                "dhash": f"{h:016x}", **info,
            })
            known_sha1.add(info["sha1"])
            known_hash.append(h)
            if idx % 20 == 0:
                LOG.info("downloaded %d/%d", idx, cfg.target)
                write_json(MANIFEST, manifest)
        browser.close()

    write_json(MANIFEST, manifest)
    LOG.info("scrape finished: %d images kept, rejected=%s",
             len(manifest), rejected)
    if len(manifest) < 150:
        LOG.warning("fewer than 150 images: raise --max-category-pages")
    return manifest


# --------------------------------------------------------------------------
# Stage 2: zero-shot annotation (Grounding DINO + SAM)
# --------------------------------------------------------------------------
class ZeroShotAnnotator:
    """Open-vocabulary boxes from Grounding DINO, masks from SAM."""

    def __init__(self, cfg: AnnotateConfig, device: str):
        import torch
        from transformers import (AutoModelForZeroShotObjectDetection,
                                  AutoProcessor, SamModel, SamProcessor)

        self.cfg = cfg
        self.device = device
        self.torch = torch
        self.det_proc = AutoProcessor.from_pretrained(cfg.detector)
        self.det_model = AutoModelForZeroShotObjectDetection.from_pretrained(
            cfg.detector).to(device).eval()
        self.sam_proc = SamProcessor.from_pretrained(cfg.segmenter)
        self.sam_model = SamModel.from_pretrained(
            cfg.segmenter).to(device).eval()
        self.class_names = list(cfg.classes)
        self.phrases = [cfg.classes[c] for c in self.class_names]
        # Grounding DINO expects lower-case phrases separated by " . "
        self.prompt = " . ".join(self.phrases) + " ."

    def _phrase_to_class(self, label: str) -> int | None:
        """Map a (possibly merged) predicted phrase back to a class index.

        DINO can emit merged spans like "robotic arm robot gripper"; the
        longest phrase contained in the span wins.
        """
        label = label.lower().strip()
        best, best_len = None, 0
        for idx, phrase in enumerate(self.phrases):
            if phrase in label and len(phrase) > best_len:
                best, best_len = idx, len(phrase)
        if best is None:
            for idx, phrase in enumerate(self.phrases):
                if label and label in phrase:
                    return idx
        return best

    def detect(self, image_rgb: np.ndarray):
        from PIL import Image
        torch = self.torch
        h, w = image_rgb.shape[:2]
        pil = Image.fromarray(image_rgb)
        inputs = self.det_proc(images=pil, text=self.prompt,
                               return_tensors="pt").to(self.device)
        with torch.inference_mode():
            outputs = self.det_model(**inputs)
        res = self.det_proc.post_process_grounded_object_detection(
            outputs, inputs["input_ids"],
            threshold=self.cfg.box_threshold,
            text_threshold=self.cfg.text_threshold,
            target_sizes=[(h, w)],
        )[0]
        labels = res["text_labels"] if "text_labels" in res else res["labels"]
        box_values = res["boxes"].tolist()
        score_values = res["scores"].tolist()
        if len(box_values) != len(score_values):
            raise ValueError(
                "Grounding DINO returned mismatched boxes and scores "
                f"({len(box_values)} boxes, {len(score_values)} scores)")
        if len(labels) != len(box_values):
            LOG.warning(
                "Grounding DINO returned mismatched detection counts "
                "(%d boxes, %d scores, %d labels); processing aligned entries",
                len(box_values), len(score_values), len(labels))
        boxes, scores, classes = [], [], []
        for box, score, label in zip(box_values, score_values, labels):
            cls = self._phrase_to_class(str(label))
            if cls is None:
                continue
            x1, y1, x2, y2 = (max(0.0, box[0]), max(0.0, box[1]),
                              min(float(w), box[2]), min(float(h), box[3]))
            if min(x2 - x1, y2 - y1) < self.cfg.min_box_side:
                continue
            boxes.append([x1, y1, x2, y2])
            scores.append(float(score))
            classes.append(cls)
        keep = self._classwise_nms(boxes, scores, classes)
        keep = keep[: self.cfg.max_per_image]
        return ([boxes[i] for i in keep], [scores[i] for i in keep],
                [classes[i] for i in keep])

    def _classwise_nms(self, boxes, scores, classes) -> list[int]:
        order = sorted(range(len(boxes)), key=lambda i: -scores[i])
        keep: list[int] = []
        for i in order:
            bi = boxes[i]
            xywh_i = [bi[0], bi[1], bi[2] - bi[0], bi[3] - bi[1]]
            suppressed = False
            for j in keep:
                if classes[j] != classes[i]:
                    continue
                bj = boxes[j]
                xywh_j = [bj[0], bj[1], bj[2] - bj[0], bj[3] - bj[1]]
                if box_iou_xywh(xywh_i, xywh_j) > self.cfg.nms_iou:
                    suppressed = True
                    break
            if not suppressed:
                keep.append(i)
        return keep

    def segment(self, image_rgb: np.ndarray, boxes: list[list[float]]):
        """One SAM forward pass for all boxes of the image."""
        from PIL import Image
        torch = self.torch
        if not boxes:
            return np.zeros((0, *image_rgb.shape[:2]), bool), []
        inputs = self.sam_proc(Image.fromarray(image_rgb),
                               input_boxes=[boxes],
                               return_tensors="pt").to(self.device)
        with torch.inference_mode():
            out = self.sam_model(**inputs, multimask_output=False)
        masks = self.sam_proc.image_processor.post_process_masks(
            out.pred_masks.cpu(), inputs["original_sizes"].cpu(),
            inputs["reshaped_input_sizes"].cpu())[0]
        masks = masks[:, 0].numpy().astype(bool)
        quality = out.iou_scores.cpu()[0, :, 0].tolist()
        return masks, quality


def mask_to_polygons(mask: np.ndarray, min_area: float = 16.0) -> list:
    """Binary mask -> COCO polygon list [[x1, y1, x2, y2, ...], ...]."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    largest = max(cv2.contourArea(c) for c in contours)
    polys = []
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:10]:
        if cv2.contourArea(cnt) < max(min_area, 0.01 * largest):
            continue
        cnt = cv2.approxPolyDP(cnt, epsilon=1.0, closed=True)
        if len(cnt) < 3:
            continue
        # +0.5: contour points are pixel centres, COCO coords are edges.
        flat = (cnt.reshape(-1, 2).astype(np.float64) + 0.5).flatten()
        polys.append([round(float(v), 2) for v in flat])
    return polys


def polygon_area_and_bbox(polys: list, height: int, width: int):
    from pycocotools import mask as mask_utils
    rles = mask_utils.frPyObjects(polys, height, width)
    rle = mask_utils.merge(rles)
    area = float(mask_utils.area(rle))
    bbox = [float(v) for v in mask_utils.toBbox(rle)]
    return area, bbox


def annotate(cfg: AnnotateConfig, device: str | None = None) -> dict:
    import torch
    manifest = read_json(MANIFEST)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    LOG.info("loading %s + %s on %s", cfg.detector, cfg.segmenter, device)
    annotator = ZeroShotAnnotator(cfg, device)

    licenses: dict[str, int] = {}
    images, annotations = [], []
    ann_id = 1
    started = time.time()
    for n, rec in enumerate(manifest, 1):
        bgr = cv2.imread(str(IMAGE_DIR / rec["file_name"]), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        lic_key = rec.get("license") or "unknown"
        if lic_key not in licenses:
            licenses[lic_key] = len(licenses) + 1
        images.append({
            "id": rec["id"], "file_name": rec["file_name"],
            "width": w, "height": h, "license": licenses[lic_key],
            "coco_url": rec.get("thumb_url", ""),
            "flickr_url": rec.get("page_url", ""),
            "date_captured": rec.get("date", ""),
            "source_title": rec["title"], "source_category": rec["category"],
            "author": rec.get("author", ""),
        })
        boxes, scores, classes = annotator.detect(rgb)
        masks, quality = annotator.segment(rgb, boxes)
        for box, score, cls, mask, q in zip(boxes, scores, classes,
                                            masks, quality, strict=True):
            det_xywh = [box[0], box[1], box[2] - box[0], box[3] - box[1]]
            polys = mask_to_polygons(mask)
            if not polys:
                continue
            area, mask_bbox = polygon_area_and_bbox(polys, h, w)
            agreement = box_iou_xywh(det_xywh, mask_bbox)
            # Both models agree -> trust the tighter mask extent.
            use_mask_box = agreement >= cfg.refine_iou
            bbox = mask_bbox if use_mask_box else det_xywh
            annotations.append({
                "id": ann_id, "image_id": rec["id"], "category_id": cls + 1,
                "bbox": [round(v, 2) for v in bbox],
                "area": round(area, 2), "segmentation": polys, "iscrowd": 0,
                "score": round(score, 4), "mask_quality": round(float(q), 4),
                "mask_box_iou": round(agreement, 4),
                "box_source": "sam_mask" if use_mask_box else "grounding_dino",
                "det_bbox": [round(v, 2) for v in det_xywh],
            })
            ann_id += 1
        if n % 10 == 0 or n == len(manifest):
            rate = (time.time() - started) / n
            LOG.info("annotated %d/%d images | %d boxes | %.1fs/img",
                     n, len(manifest), len(annotations), rate)

    coco = {
        "info": {
            "description": "Industrial robot arms - zero-shot annotated "
                           "(Grounding DINO + SAM) from Wikimedia Commons",
            "version": "1.0", "year": datetime.now(timezone.utc).year,
            "date_created": datetime.now(timezone.utc).isoformat(),
            "contributor": "collect_and_annotate.py",
            "detector": cfg.detector, "segmenter": cfg.segmenter,
            "prompt": annotator.prompt,
            "box_threshold": cfg.box_threshold,
            "text_threshold": cfg.text_threshold,
        },
        "licenses": [{"id": i, "name": name,
                      "url": _license_url(manifest, name)}
                     for name, i in licenses.items()],
        "images": images,
        "annotations": annotations,
        "categories": [{"id": i + 1, "name": name,
                        "supercategory": "industrial_scene"}
                       for i, name in enumerate(annotator.class_names)],
    }
    write_json(ALL_JSON, coco)
    LOG.info("wrote %s: %d images, %d annotations", ALL_JSON, len(images),
             len(annotations))
    return coco


def _license_url(manifest: list[dict], name: str) -> str:
    for rec in manifest:
        if (rec.get("license") or "unknown") == name and rec.get(
                "license_url"):
            return rec["license_url"]
    return ""


# --------------------------------------------------------------------------
# Stage 3: stratified split
# --------------------------------------------------------------------------
def stratified_split(coco: dict, val_fraction: float = 0.2,
                     seed: int = 42) -> tuple[dict, dict]:
    """Image-level split stratified on the rarest class present per image.

    Splitting by image (never by annotation) prevents leakage of the same
    scene into both sets.
    """
    counts: dict[int, int] = {}
    for ann in coco["annotations"]:
        counts[ann["category_id"]] = counts.get(ann["category_id"], 0) + 1
    per_image: dict[int, set] = {img["id"]: set() for img in coco["images"]}
    for ann in coco["annotations"]:
        per_image[ann["image_id"]].add(ann["category_id"])

    def stratum(img_id: int) -> int:
        cats = per_image[img_id]
        return min(cats, key=lambda c: counts[c]) if cats else 0

    groups: dict[int, list[int]] = {}
    for img_id in per_image:
        groups.setdefault(stratum(img_id), []).append(img_id)
    rng = random.Random(seed)
    val_ids: set[int] = set()
    for ids in groups.values():
        ids = sorted(ids)
        rng.shuffle(ids)
        val_ids.update(ids[: round(len(ids) * val_fraction)])

    def subset(keep) -> dict:
        out = {k: v for k, v in coco.items()
               if k not in ("images", "annotations")}
        out["images"] = [i for i in coco["images"] if keep(i["id"])]
        out["annotations"] = [a for a in coco["annotations"]
                              if keep(a["image_id"])]
        return out

    return (subset(lambda i: i not in val_ids),
            subset(lambda i: i in val_ids))


def split(val_fraction: float, seed: int) -> None:
    coco = read_json(ALL_JSON)
    train, val = stratified_split(coco, val_fraction, seed)
    write_json(ANN_DIR / "instances_train.json", train)
    write_json(ANN_DIR / "instances_val.json", val)
    LOG.info("split: train=%d images/%d anns, val=%d images/%d anns",
             len(train["images"]), len(train["annotations"]),
             len(val["images"]), len(val["annotations"]))


# --------------------------------------------------------------------------
# Stage 4: strict COCO validation
# --------------------------------------------------------------------------
REQUIRED_TOP = {"info": dict, "licenses": list, "images": list,
                "annotations": list, "categories": list}
REQUIRED_IMAGE = {"id": int, "file_name": str, "width": int, "height": int}
REQUIRED_ANN = {"id": int, "image_id": int, "category_id": int,
                "bbox": list, "area": (int, float), "iscrowd": int,
                "segmentation": (list, dict)}
REQUIRED_CAT = {"id": int, "name": str, "supercategory": str}


def _check_fields(obj: dict, spec: dict, where: str, errors: list) -> bool:
    ok = True
    for key, typ in spec.items():
        if key not in obj:
            errors.append(f"{where}: missing '{key}'")
            ok = False
        elif isinstance(obj[key], bool) or not isinstance(obj[key], typ):
            errors.append(f"{where}: '{key}' has type "
                          f"{type(obj[key]).__name__}")
            ok = False
    return ok


def validate_coco(coco: dict, image_dir: Path | None = None,
                  area_tolerance: float = 0.02) -> list[str]:
    """Return a list of human-readable violations (empty == valid).

    Checks the schema, referential integrity, and the geometry: every box
    lies inside its image, has positive size, and every polygon is
    well-formed with an area that matches the stored `area`.
    """
    errors: list[str] = []
    if not isinstance(coco, dict):
        return ["root is not an object"]
    for key, typ in REQUIRED_TOP.items():
        if not isinstance(coco.get(key), typ):
            errors.append(f"top-level '{key}' missing or not {typ.__name__}")
    if errors:
        return errors

    license_ids = {lic.get("id") for lic in coco["licenses"]}
    cat_ids: set[int] = set()
    for cat in coco["categories"]:
        if _check_fields(cat, REQUIRED_CAT, f"category {cat.get('id')}",
                         errors):
            if cat["id"] in cat_ids:
                errors.append(f"duplicate category id {cat['id']}")
            cat_ids.add(cat["id"])

    images: dict[int, dict] = {}
    for img in coco["images"]:
        where = f"image {img.get('id')}"
        if not _check_fields(img, REQUIRED_IMAGE, where, errors):
            continue
        if img["id"] in images:
            errors.append(f"duplicate image id {img['id']}")
        if img["width"] <= 0 or img["height"] <= 0:
            errors.append(f"{where}: non-positive size")
        if "license" in img and img["license"] not in license_ids:
            errors.append(f"{where}: unknown license {img['license']}")
        if image_dir is not None:
            path = image_dir / img["file_name"]
            if not path.exists():
                errors.append(f"{where}: file {path} missing")
            else:
                arr = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if arr is None or arr.shape[:2] != (img["height"],
                                                    img["width"]):
                    errors.append(f"{where}: stored size != decoded size")
        images[img["id"]] = img

    ann_ids: set[int] = set()
    for ann in coco["annotations"]:
        where = f"annotation {ann.get('id')}"
        if not _check_fields(ann, REQUIRED_ANN, where, errors):
            continue
        if ann["id"] in ann_ids:
            errors.append(f"duplicate annotation id {ann['id']}")
        ann_ids.add(ann["id"])
        img = images.get(ann["image_id"])
        if img is None:
            errors.append(f"{where}: unknown image_id {ann['image_id']}")
            continue
        if ann["category_id"] not in cat_ids:
            errors.append(f"{where}: unknown category {ann['category_id']}")
        if ann["iscrowd"] not in (0, 1):
            errors.append(f"{where}: iscrowd must be 0 or 1")
        errors.extend(_check_bbox(ann, img, where))
        errors.extend(_check_segmentation(ann, img, where, area_tolerance))
    return errors


def _check_bbox(ann: dict, img: dict, where: str) -> list[str]:
    bbox = ann["bbox"]
    if len(bbox) != 4 or not all(isinstance(v, (int, float)) for v in bbox):
        return [f"{where}: bbox must be 4 numbers [x, y, w, h]"]
    x, y, w, h = bbox
    errs = []
    if w <= 0 or h <= 0:
        errs.append(f"{where}: bbox has non-positive size {bbox}")
    eps = 1e-3
    if x < -eps or y < -eps or x + w > img["width"] + eps \
            or y + h > img["height"] + eps:
        errs.append(f"{where}: bbox {bbox} outside image "
                    f"{img['width']}x{img['height']}")
    if ann["area"] <= 0:
        errs.append(f"{where}: area must be positive")
    return errs


def _check_segmentation(ann: dict, img: dict, where: str,
                        tol: float) -> list[str]:
    seg = ann["segmentation"]
    if ann["iscrowd"] == 0:
        if not isinstance(seg, list) or not seg:
            return [f"{where}: iscrowd=0 requires a polygon list"]
        for poly in seg:
            if not isinstance(poly, list) or len(poly) < 6 \
                    or len(poly) % 2:
                return [f"{where}: polygon needs >=3 (x, y) pairs"]
        area, _ = polygon_area_and_bbox(seg, img["height"], img["width"])
        if abs(area - ann["area"]) > tol * max(area, 1.0):
            return [f"{where}: area {ann['area']} != polygon area {area:.1f}"]
    elif not (isinstance(seg, dict) and {"counts", "size"} <= seg.keys()):
        return [f"{where}: iscrowd=1 requires RLE {{counts, size}}"]
    return []


def validate(paths: list[Path], check_files: bool = True) -> bool:
    from pycocotools.coco import COCO
    all_ok = True
    for path in paths:
        coco = read_json(path)
        errors = validate_coco(coco, IMAGE_DIR if check_files else None)
        if errors:
            all_ok = False
            LOG.error("%s: %d violations", path, len(errors))
            for err in errors[:25]:
                LOG.error("  - %s", err)
            continue
        # Second, independent opinion: the reference implementation.
        with contextlib.redirect_stdout(io.StringIO()):
            api = COCO(str(path))
        LOG.info("%s: VALID (%d images, %d annotations, %d categories; "
                 "pycocotools index ok: %d imgs)", path.name,
                 len(coco["images"]), len(coco["annotations"]),
                 len(coco["categories"]), len(api.getImgIds()))
    return all_ok


# --------------------------------------------------------------------------
# Stage 5: preview sheet
# --------------------------------------------------------------------------
PALETTE = [(60, 76, 231), (113, 204, 46), (219, 152, 52), (15, 196, 241)]


def draw_annotations(img: np.ndarray, anns: list[dict],
                     cat_names: dict[int, str]) -> np.ndarray:
    out = img.copy()
    overlay = img.copy()
    for ann in anns:
        color = PALETTE[(ann["category_id"] - 1) % len(PALETTE)]
        for poly in ann["segmentation"]:
            pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
            cv2.fillPoly(overlay, [pts.astype(np.int32)], color)
        x, y, w, h = (int(round(v)) for v in ann["bbox"])
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 3)
        label = f"{cat_names[ann['category_id']]} {ann.get('score', 1):.2f}"
        cv2.putText(out, label, (x + 4, max(y + 22, 22)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    return cv2.addWeighted(overlay, 0.35, out, 0.65, 0)


def preview(out_path: Path, n: int = 12, tile: int = 360) -> None:
    coco = read_json(ALL_JSON)
    cat_names = {c["id"]: c["name"] for c in coco["categories"]}
    by_image: dict[int, list] = {}
    for ann in coco["annotations"]:
        by_image.setdefault(ann["image_id"], []).append(ann)
    chosen = [img for img in coco["images"] if by_image.get(img["id"])]
    chosen = random.Random(3).sample(chosen, min(n, len(chosen)))
    tiles = []
    for img in chosen:
        arr = cv2.imread(str(IMAGE_DIR / img["file_name"]))
        arr = draw_annotations(arr, by_image[img["id"]], cat_names)
        scale = tile / max(arr.shape[:2])
        arr = cv2.resize(arr, None, fx=scale, fy=scale,
                         interpolation=cv2.INTER_AREA)
        canvas = np.full((tile, tile, 3), 255, np.uint8)
        canvas[:arr.shape[0], :arr.shape[1]] = arr
        tiles.append(canvas)
    while len(tiles) % 4:
        tiles.append(np.full((tile, tile, 3), 255, np.uint8))
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.vstack(rows),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    LOG.info("preview written to %s", out_path)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("stage", choices=["scrape", "annotate", "split",
                                     "validate", "preview", "all"])
    p.add_argument("--target", type=int, default=200)
    p.add_argument("--min-side", type=int, default=1000)
    p.add_argument("--max-category-pages", type=int, default=60)
    p.add_argument("--browser-channel", default="msedge",
                   help="installed browser to drive ('' = bundled chromium)")
    p.add_argument("--detector", default=AnnotateConfig.detector)
    p.add_argument("--segmenter", default=AnnotateConfig.segmenter)
    p.add_argument("--box-threshold", type=float, default=0.35)
    p.add_argument("--text-threshold", type=float, default=0.25)
    p.add_argument("--device", default=None)
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-file-check", action="store_true")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.verbose)
    stages = (["scrape", "annotate", "split", "validate", "preview"]
              if args.stage == "all" else [args.stage])
    for stage in stages:
        LOG.info("==== stage: %s ====", stage)
        if stage == "scrape":
            scrape(ScrapeConfig(target=args.target, min_side=args.min_side,
                                max_category_pages=args.max_category_pages,
                                browser_channel=args.browser_channel or None))
        elif stage == "annotate":
            annotate(AnnotateConfig(detector=args.detector,
                                    segmenter=args.segmenter,
                                    box_threshold=args.box_threshold,
                                    text_threshold=args.text_threshold),
                     args.device)
        elif stage == "split":
            split(args.val_fraction, args.seed)
        elif stage == "validate":
            paths = [p for p in (ALL_JSON, ANN_DIR / "instances_train.json",
                                 ANN_DIR / "instances_val.json")
                     if p.exists()]
            if not paths or not validate(paths, not args.no_file_check):
                LOG.error("COCO validation FAILED - fix before Phase 2")
                return 1
        elif stage == "preview":
            preview(Path("docs") / "annotated_samples.jpg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
