"""COCO JSON -> PyTorch Dataset with an exact OpenCV geometry pipeline.

Design
------
* The COCO parser is written from scratch (no pycocotools / torchvision).
* Every geometric operation (random scale, rotation, shear, translation,
  horizontal flip *and* the final letterbox resize) is folded into ONE
  3x3 affine matrix ``M``. The image is resampled exactly once, so there is
  no compounding interpolation blur, and the same ``M`` moves boxes and
  masks, so they cannot drift apart.
* Coordinate convention: COCO uses continuous *edge* coordinates (pixel
  ``i`` spans ``[i, i + 1)``) while ``cv2.warpAffine`` works on pixel
  *centres*. Matrices are built in edge space and converted with
  ``T(-0.5) @ M @ T(+0.5)`` before calling OpenCV; skipping this produces
  a systematic half-pixel shift that grows with the scale factor.
* Boxes after rotation/shear are recomputed from the warped instance mask
  (tight box). Transforming the 4 box corners instead inflates the box
  (the rotated rectangle's bounding box). Corner transformation is only
  used as a fallback for annotations without a mask.
* Instances pushed mostly out of frame are dropped by a *visibility* test:
  visible mask area / (original mask area * |det A|) < ``min_visibility``.

Run ``python dataset.py --self-test`` for the geometry property tests and
``python dataset.py --visualize`` for an augmentation preview sheet.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

PAD_VALUE = 114  # neutral grey used for letterbox / out-of-frame pixels
DEFAULT_STATS = Path("data") / "channel_stats.json"


# --------------------------------------------------------------------------
# Affine geometry (pure numpy, unit-tested in run_self_tests)
# --------------------------------------------------------------------------
def translation(tx: float, ty: float) -> np.ndarray:
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], dtype=np.float64)


def edge_to_center(m_edge: np.ndarray) -> np.ndarray:
    """Convert an edge-coordinate matrix to OpenCV's pixel-centre space."""
    return translation(-0.5, -0.5) @ m_edge @ translation(0.5, 0.5)


def letterbox_matrix(width: int, height: int, size: int) -> np.ndarray:
    """Aspect-preserving resize of (width, height) into a size x size canvas,
    centred, in edge coordinates."""
    s = size / max(width, height)
    dx = (size - width * s) / 2.0
    dy = (size - height * s) / 2.0
    return np.array([[s, 0, dx], [0, s, dy], [0, 0, 1]], dtype=np.float64)


@dataclass
class AugmentConfig:
    scale: tuple[float, float] = (0.75, 1.25)
    rotation_deg: float = 15.0
    shear_deg: float = 5.0
    translate: float = 0.10
    hflip_p: float = 0.5
    hsv_gain: tuple[float, float, float] = (0.015, 0.5, 0.35)
    min_visibility: float = 0.25
    min_box_side: float = 2.0


def random_affine(width: int, height: int, cfg: AugmentConfig,
                  rng: np.random.Generator) -> np.ndarray:
    """Random scale/rotate/shear/flip about the image centre + translation."""
    cx, cy = width / 2.0, height / 2.0
    angle = math.radians(rng.uniform(-cfg.rotation_deg, cfg.rotation_deg))
    scale = rng.uniform(*cfg.scale)
    shear = math.radians(rng.uniform(-cfg.shear_deg, cfg.shear_deg))
    flip = -1.0 if rng.random() < cfg.hflip_p else 1.0
    tx = rng.uniform(-cfg.translate, cfg.translate) * width
    ty = rng.uniform(-cfg.translate, cfg.translate) * height

    cos, sin = math.cos(angle), math.sin(angle)
    rot_scale = np.array([[scale * cos, -scale * sin, 0],
                          [scale * sin, scale * cos, 0],
                          [0, 0, 1]], dtype=np.float64)
    shear_m = np.array([[1, math.tan(shear), 0], [0, 1, 0], [0, 0, 1]],
                       dtype=np.float64)
    flip_m = np.diag([flip, 1.0, 1.0])
    return (translation(cx + tx, cy + ty) @ rot_scale @ shear_m @ flip_m
            @ translation(-cx, -cy))


def transform_points(points: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Apply a 3x3 affine matrix to (N, 2) points."""
    homo = np.hstack([points, np.ones((len(points), 1))])
    return (homo @ m.T)[:, :2]


def transform_boxes_corners(boxes_xyxy: np.ndarray,
                            m: np.ndarray) -> np.ndarray:
    """Axis-aligned hull of the 4 transformed corners (fallback path)."""
    if len(boxes_xyxy) == 0:
        return boxes_xyxy.reshape(0, 4)
    x1, y1, x2, y2 = boxes_xyxy.T
    corners = np.stack([np.stack([x1, y1], 1), np.stack([x2, y1], 1),
                        np.stack([x2, y2], 1), np.stack([x1, y2], 1)], 1)
    moved = transform_points(corners.reshape(-1, 2), m).reshape(-1, 4, 2)
    return np.concatenate([moved.min(1), moved.max(1)], axis=1)


def mask_to_box(mask: np.ndarray) -> np.ndarray | None:
    """Tight box of a binary mask in edge coordinates, None if empty."""
    ys = np.flatnonzero(mask.any(axis=1))
    if ys.size == 0:
        return None
    xs = np.flatnonzero(mask.any(axis=0))
    return np.array([xs[0], ys[0], xs[-1] + 1, ys[-1] + 1], dtype=np.float64)


def polygons_to_mask(polygons: list, height: int, width: int) -> np.ndarray:
    """Rasterise COCO polygons (edge coords) with 1/16 px precision."""
    mask = np.zeros((height, width), dtype=np.uint8)
    shift = 4
    pts = [np.round((np.asarray(p, np.float64).reshape(-1, 2) - 0.5)
                    * (1 << shift)).astype(np.int32) for p in polygons]
    cv2.fillPoly(mask, pts, 1, lineType=cv2.LINE_8, shift=shift)
    return mask


def warp(image: np.ndarray, m_edge: np.ndarray, size: int,
         is_mask: bool = False) -> np.ndarray:
    m_cv = edge_to_center(m_edge)[:2]
    return cv2.warpAffine(
        image, m_cv, (size, size),
        flags=cv2.INTER_NEAREST if is_mask else cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0 if is_mask else (PAD_VALUE,) * 3)


def hsv_jitter(image_bgr: np.ndarray, gains: tuple[float, float, float],
               rng: np.random.Generator) -> np.ndarray:
    """Photometric jitter: geometry-neutral, so labels are unaffected."""
    r = rng.uniform(-1, 1, 3) * np.asarray(gains) + 1
    hue, sat, val = cv2.split(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV))
    x = np.arange(256, dtype=np.float64)
    lut_h = ((x * r[0]) % 180).astype(np.uint8)
    lut_s = np.clip(x * r[1], 0, 255).astype(np.uint8)
    lut_v = np.clip(x * r[2], 0, 255).astype(np.uint8)
    hsv = cv2.merge([cv2.LUT(hue, lut_h), cv2.LUT(sat, lut_s),
                     cv2.LUT(val, lut_v)])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
def load_channel_stats(path: Path = DEFAULT_STATS):
    if path.exists():
        stats = json.loads(path.read_text())
        return stats["mean"], stats["std"]
    return [0.5, 0.5, 0.5], [0.25, 0.25, 0.25]


class CocoDetectionDataset(Dataset):
    """Yields ``(image_tensor, target)`` from a COCO instances file.

    ``target`` keys: ``boxes`` (N, 4) xyxy float32 in network-input pixels,
    ``labels`` (N,) int64 in ``[0, num_classes)``, ``masks`` (N, S, S) uint8
    (if ``return_masks``), ``image_id``, ``orig_size`` (h, w) and
    ``inv_matrix`` (3x3) mapping network coordinates back to the original
    image (needed to evaluate predictions in COCO space).
    """

    def __init__(self, ann_file: str | Path, image_dir: str | Path,
                 image_size: int = 320, train: bool = False,
                 augment: AugmentConfig | None = None,
                 mean=None, std=None, return_masks: bool = True,
                 seed: int = 0):
        self.ann_file = Path(ann_file)
        self.image_dir = Path(image_dir)
        self.size = image_size
        self.train = train
        self.aug = augment or AugmentConfig()
        default_mean, default_std = load_channel_stats()
        self.mean = np.asarray(mean or default_mean, np.float32)
        self.std = np.asarray(std or default_std, np.float32)
        self.return_masks = return_masks
        self.rng = np.random.default_rng(seed)
        self._parse()

    def _parse(self) -> None:
        coco = json.loads(self.ann_file.read_text(encoding="utf-8"))
        cats = sorted(coco["categories"], key=lambda c: c["id"])
        self.cat_ids = [c["id"] for c in cats]
        self.class_names = [c["name"] for c in cats]
        self.cat_to_label = {cid: i for i, cid in enumerate(self.cat_ids)}
        self.images = sorted(coco["images"], key=lambda i: i["id"])
        self.anns_by_image: dict[int, list[dict]] = {
            img["id"]: [] for img in self.images}
        for ann in coco["annotations"]:
            if ann.get("iscrowd", 0) == 0 and ann["image_id"] in \
                    self.anns_by_image:
                self.anns_by_image[ann["image_id"]].append(ann)

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    def __len__(self) -> int:
        return len(self.images)

    def load_raw(self, index: int):
        info = self.images[index]
        image = cv2.imread(str(self.image_dir / info["file_name"]),
                           cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(self.image_dir / info["file_name"])
        anns = self.anns_by_image[info["id"]]
        h, w = image.shape[:2]
        boxes = np.array([[a["bbox"][0], a["bbox"][1],
                           a["bbox"][0] + a["bbox"][2],
                           a["bbox"][1] + a["bbox"][3]] for a in anns],
                         dtype=np.float64).reshape(-1, 4)
        labels = np.array([self.cat_to_label[a["category_id"]]
                           for a in anns], dtype=np.int64)
        masks = [polygons_to_mask(a["segmentation"], h, w)
                 if a.get("segmentation") else None for a in anns]
        return info, image, boxes, labels, masks

    def build_matrix(self, width: int, height: int) -> np.ndarray:
        letterbox = letterbox_matrix(width, height, self.size)
        if not self.train:
            return letterbox
        return letterbox @ random_affine(width, height, self.aug, self.rng)

    def apply(self, image, boxes, labels, masks, m_edge):
        """Warp image + labels with one matrix. Returns uint8 BGR image."""
        out_img = warp(image, m_edge, self.size)
        det = abs(np.linalg.det(m_edge[:2, :2]))
        corner_boxes = transform_boxes_corners(boxes, m_edge)
        keep_boxes, keep_labels, keep_masks = [], [], []
        for i, label in enumerate(labels):
            if masks[i] is not None:
                warped = warp(masks[i], m_edge, self.size, is_mask=True)
                box = mask_to_box(warped)
                if box is None:
                    continue
                visibility = warped.sum() / max(masks[i].sum() * det, 1e-6)
            else:
                warped = None
                box = np.clip(corner_boxes[i], 0, self.size)
                full = corner_boxes[i]
                full_area = max((full[2] - full[0]) * (full[3] - full[1]),
                                1e-6)
                visibility = (box[2] - box[0]) * (box[3] - box[1]) / full_area
            if visibility < self.aug.min_visibility:
                continue
            if min(box[2] - box[0], box[3] - box[1]) < self.aug.min_box_side:
                continue
            keep_boxes.append(box)
            keep_labels.append(label)
            keep_masks.append(warped if warped is not None else
                              _box_mask(box, self.size))
        boxes_out = np.array(keep_boxes, np.float32).reshape(-1, 4)
        masks_out = (np.stack(keep_masks) if keep_masks else
                     np.zeros((0, self.size, self.size), np.uint8))
        return out_img, boxes_out, np.array(keep_labels, np.int64), masks_out

    def normalize(self, image_bgr: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        rgb = (rgb / 255.0 - self.mean) / self.std
        return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))

    def __getitem__(self, index: int):
        info, image, boxes, labels, masks = self.load_raw(index)
        h, w = image.shape[:2]
        m_edge = self.build_matrix(w, h)
        img, boxes, labels, masks = self.apply(image, boxes, labels, masks,
                                               m_edge)
        if self.train:
            img = hsv_jitter(img, self.aug.hsv_gain, self.rng)
        target = {
            "boxes": torch.from_numpy(boxes),
            "labels": torch.from_numpy(labels),
            "image_id": int(info["id"]),
            "orig_size": (h, w),
            "inv_matrix": torch.from_numpy(
                np.linalg.inv(m_edge).astype(np.float32)),
        }
        if self.return_masks:
            target["masks"] = torch.from_numpy(masks)
        return self.normalize(img), target

    def denormalize(self, tensor: torch.Tensor) -> np.ndarray:
        """CHW normalised tensor -> HWC uint8 RGB (for logging)."""
        arr = tensor.detach().cpu().numpy().transpose(1, 2, 0)
        arr = (arr * self.std + self.mean) * 255.0
        return np.clip(arr, 0, 255).astype(np.uint8)


def _box_mask(box: np.ndarray, size: int) -> np.ndarray:
    mask = np.zeros((size, size), np.uint8)
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    mask[y1:y2, x1:x2] = 1
    return mask


def collate_fn(batch):
    images = torch.stack([b[0] for b in batch])
    targets = [b[1] for b in batch]
    return images, targets


def seed_worker(worker_id: int) -> None:  # noqa: ARG001 - DataLoader API
    """Give each worker its own reproducible augmentation stream."""
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(torch.initial_seed() % 2 ** 32)


def build_dataloader(dataset: CocoDetectionDataset, batch_size: int,
                     shuffle: bool, workers: int, seed: int) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=workers, collate_fn=collate_fn,
                      worker_init_fn=seed_worker if workers else None,
                      generator=generator, drop_last=shuffle,
                      persistent_workers=workers > 0)


def compute_channel_stats(ann_file: Path, image_dir: Path,
                          out: Path = DEFAULT_STATS) -> dict:
    """Per-channel RGB mean/std of the *training* images (no leakage)."""
    coco = json.loads(Path(ann_file).read_text(encoding="utf-8"))
    total = np.zeros(3)
    total_sq = np.zeros(3)
    count = 0
    for img in coco["images"]:
        arr = cv2.imread(str(Path(image_dir) / img["file_name"]))
        arr = cv2.resize(arr, (256, 256), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB).reshape(-1, 3) / 255.0
        total += rgb.sum(0)
        total_sq += (rgb ** 2).sum(0)
        count += len(rgb)
    mean = total / count
    std = np.sqrt(total_sq / count - mean ** 2)
    stats = {"mean": mean.round(5).tolist(), "std": std.round(5).tolist(),
             "source": str(ann_file), "images": len(coco["images"])}
    out.write_text(json.dumps(stats, indent=1))
    return stats


# --------------------------------------------------------------------------
# Geometry property tests
# --------------------------------------------------------------------------
def run_self_tests() -> bool:
    rng = np.random.default_rng(0)
    results = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")

    # 1. matrices are invertible and round-trip points exactly
    cfg = AugmentConfig()
    pts = rng.uniform(0, 1000, (50, 2))
    err = 0.0
    for _ in range(100):
        m = letterbox_matrix(1600, 1067, 320) @ random_affine(
            1600, 1067, cfg, rng)
        back = transform_points(transform_points(pts, m), np.linalg.inv(m))
        err = max(err, np.abs(back - pts).max())
    check("affine round trip", err < 1e-8, f"(max err {err:.2e} px)")

    # 2. letterbox maps boxes analytically: x' = s*x + dx
    m = letterbox_matrix(1600, 800, 320)
    box = np.array([[400.0, 200.0, 1200.0, 600.0]])
    got = transform_boxes_corners(box, m)[0]
    s, dy = 0.2, (320 - 800 * 0.2) / 2
    want = np.array([80, 200 * s + dy, 240, 600 * s + dy])
    check("letterbox box mapping", np.allclose(got, want), f"{got}")

    # 3. horizontal flip in edge coords: [0, 10) -> [W-10, W)
    flip = translation(100, 0) @ np.diag([-1.0, 1, 1])
    got = transform_boxes_corners(np.array([[0.0, 0, 10, 10]]), flip)[0]
    check("hflip edge convention", np.allclose(got, [90, 0, 100, 10]),
          f"{got}")

    # 4. the warped *mask* lands where the transformed *box* says
    #    (scale + translate + flip only). Error budget per edge: 0.5px
    #    quantisation of the output grid, plus 0.5 source px from polygon
    #    rasterisation and 0.5 source px from nearest-neighbour lookup, both
    #    magnified by the total scale s  ->  bound = 0.5 + s.
    size = 320
    no_rot = AugmentConfig(rotation_deg=0, shear_deg=0)
    bound = 0.5 + (size / 640) * no_rot.scale[1] + 1e-6
    worst = 0.0
    for _ in range(50):
        h, w = 480, 640
        x1, y1 = rng.uniform(50, 300), rng.uniform(50, 200)
        bx = np.array([x1, y1, x1 + rng.uniform(40, 250),
                       y1 + rng.uniform(40, 200)])
        poly = [[bx[0], bx[1], bx[2], bx[1], bx[2], bx[3], bx[0], bx[3]]]
        mask = polygons_to_mask(poly, h, w)
        m = letterbox_matrix(w, h, size) @ random_affine(w, h, no_rot, rng)
        from_mask = mask_to_box(warp(mask, m, size, is_mask=True))
        from_box = np.clip(transform_boxes_corners(bx[None], m)[0], 0, size)
        if from_mask is not None:
            worst = max(worst, np.abs(from_mask - from_box).max())
    check("mask vs box agreement (no rotation)", worst <= bound,
          f"(max dev {worst:.3f} px, bound {bound:.3f} px)")

    # 5. exact 90-degree rotation of a square image swaps box axes
    w = h = 200
    rot90 = (translation(100, 100) @ np.array([[0, -1, 0], [1, 0, 0],
                                               [0, 0, 1]], float)
             @ translation(-100, -100))
    mask = polygons_to_mask([[20, 40, 60, 40, 60, 140, 20, 140]], h, w)
    got = mask_to_box(warp(mask, rot90, 200, is_mask=True))
    want = transform_boxes_corners(np.array([[20.0, 40, 60, 140]]), rot90)[0]
    check("90deg rotation", np.abs(got - want).max() <= 1.0,
          f"mask={got} analytic={want}")

    # 6. under rotation the mask box is tighter than the corner box
    rot_cfg = AugmentConfig(rotation_deg=40)
    tighter = True
    for _ in range(30):
        m = letterbox_matrix(640, 480, size) @ random_affine(
            640, 480, rot_cfg, rng)
        poly = [[200, 150, 420, 150, 420, 330, 200, 330]]
        mb = mask_to_box(warp(polygons_to_mask(poly, 480, 640), m, size,
                              is_mask=True))
        cb = transform_boxes_corners(np.array([[200.0, 150, 420, 330]]), m)[0]
        if mb is not None:
            tighter &= bool(np.all(mb[:2] >= np.floor(cb[:2]) - 1)
                            and np.all(mb[2:] <= np.ceil(cb[2:]) + 1))
    check("mask box contained in corner box", tighter)

    # 7. visibility: a box pushed off-canvas is dropped
    ds = CocoDetectionDataset.__new__(CocoDetectionDataset)
    ds.size, ds.aug = 100, AugmentConfig()
    img = np.zeros((100, 100, 3), np.uint8)
    poly = [[0, 0, 30, 0, 30, 30, 0, 30]]
    shift = translation(-25, 0)  # 5/30 of the object stays visible
    _, b, _, _ = ds.apply(img, np.array([[0.0, 0, 30, 30]]), np.array([0]),
                          [polygons_to_mask(poly, 100, 100)], shift)
    check("visibility filter drops 17%-visible box", len(b) == 0)

    print(f"\n{sum(results)}/{len(results)} geometry tests passed")
    return all(results)


def visualize(ann_file: Path, image_dir: Path, out: Path,
              n_images: int = 3, n_aug: int = 4) -> None:
    ds = CocoDetectionDataset(ann_file, image_dir, image_size=320,
                              train=True, seed=7)
    colors = [(231, 76, 60), (46, 204, 113), (52, 152, 219)]
    rows = []
    picks = [i for i in range(len(ds)) if ds.anns_by_image[
        ds.images[i]["id"]]][:n_images * 7:7]
    for idx in picks:
        tiles = []
        for k in range(n_aug + 1):
            ds.train = k > 0
            tensor, target = ds[idx]
            img = ds.denormalize(tensor).copy()
            overlay = img.copy()
            for box, label, mask in zip(target["boxes"].numpy(),
                                        target["labels"].numpy(),
                                        target["masks"].numpy(), strict=True):
                color = colors[label % 3]
                overlay[mask.astype(bool)] = color
                x1, y1, x2, y2 = box.round().astype(int)
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            img = cv2.addWeighted(overlay, 0.35, img, 0.65, 0)
            cv2.putText(img, "letterbox only" if k == 0 else f"aug #{k}",
                        (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 2, cv2.LINE_AA)
            tiles.append(img)
        rows.append(np.hstack(tiles))
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
    print(f"wrote {out}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Dataset utilities")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--visualize", action="store_true")
    p.add_argument("--stats", action="store_true",
                   help="compute train-set channel mean/std")
    p.add_argument("--ann", default="data/annotations/instances_train.json")
    p.add_argument("--images", default="data/images")
    args = p.parse_args(argv)
    ok = True
    if args.self_test:
        ok = run_self_tests()
    if args.stats:
        print(compute_channel_stats(Path(args.ann), Path(args.images)))
    if args.visualize:
        visualize(Path(args.ann), Path(args.images),
                  Path("docs") / "augmentations.jpg")
    if not (args.self_test or args.stats or args.visualize):
        ds = CocoDetectionDataset(args.ann, args.images, train=True)
        img, target = ds[0]
        print(len(ds), "images | sample", tuple(img.shape),
              {k: (tuple(v.shape) if hasattr(v, "shape") else v)
               for k, v in target.items()})
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
