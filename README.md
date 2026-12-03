# Industrial Robot-Arm Vision Pipeline
### Automated curation → zero-shot labels → from-scratch CNN → agentic RAG auditor

**Author:** Prathamesh Kothalkar · **Track:** AI / ML Engineering · Augle AI Intern Assignment

An end-to-end, reproducible pipeline that **scrapes** high-resolution photos of
industrial robot arms with Playwright, **auto-labels** them with Grounding DINO +
SAM into strictly validated **COCO JSON**, trains a **custom anchor-free CNN
detector from scratch** with a hand-written PyTorch loop, and lets you
**interrogate the dataset and the training run in plain English** through a
tool-calling RAG agent.

| Deliverable | What it does | Highlights |
|---|---|---|
| [`collect_and_annotate.py`](collect_and_annotate.py) | Playwright crawler + Grounding DINO/SAM auto-labeller + COCO writer/validator | License/author provenance per image, SHA-1 + perceptual-hash dedup, box↔mask agreement score per label, strict validator + pycocotools cross-check |
| [`dataset.py`](dataset.py) | From-scratch COCO parser, PyTorch `Dataset`, OpenCV geometry | One affine matrix for all transforms, exact half-pixel convention, mask-derived boxes under rotation, 7 geometry property tests |
| [`train.py`](train.py) | Custom CNN (`RoboNet`), custom loss, manual loop, TensorBoard | Focal + GIoU loss, AMP-safe clipping, warmup-cosine LR, early stopping, full resume, COCO mAP every epoch |
| [`llm_auditor.py`](llm_auditor.py) | Agentic RAG over the COCO JSON + training log | Semantic chunking, hybrid BM25 + dense retrieval (RRF), 6 tools, citation grounding check |
| [`requirements.txt`](requirements.txt) | Exact pins for every dependency | Tested on Python 3.12 |

---

## 1. Architecture

```mermaid
flowchart LR
    subgraph P1[Phase 1 - collect_and_annotate.py]
        A[Wikimedia Commons<br/>category tree] -->|Playwright crawl| B[filter: min side ≥1000px<br/>SHA-1 + dHash dedup]
        B --> C[Grounding DINO<br/>text-prompted boxes]
        C --> D[SAM<br/>box-prompted masks]
        D --> E[COCO JSON<br/>+ provenance fields]
        E --> F{strict validator<br/>+ pycocotools}
        F -->|stratified split| G[(instances_train / val)]
    end
    subgraph P2[Phase 2 - dataset.py + train.py]
        G --> H[COCO parser + one-matrix<br/>OpenCV affine pipeline]
        H --> I[RoboNet<br/>residual CNN + FPN]
        I --> J[focal + GIoU loss<br/>manual loop]
        J --> K[(checkpoints, TensorBoard,<br/>metrics.jsonl)]
    end
    subgraph P3[Phase 3 - llm_auditor.py]
        G --> L[semantic chunks]
        K --> L
        L --> M[(vector store + BM25)]
        M --> N[LLM agent]
        N <-->|function calls| O[area / small-box / balance /<br/>anomaly / training tools]
        N --> P[cited answer +<br/>grounding check]
    end
```

**Object category:** industrial robot arms. Classes: `robotic_arm`, `gripper`,
`person` (people working next to robots — the human–robot-safety context).
The mix naturally produces class imbalance and small objects (grippers), which
is exactly what the auditor is built to detect.

---

## 2. Quick start

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
playwright install chromium        # skip on Windows: the installed Edge is used

# LLM backend for Phase 3 (local, free). Any OpenAI-compatible API also works.
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
```

Run the whole pipeline (each command logs to the console; `tee` keeps a copy):

```bash
mkdir logs
python collect_and_annotate.py all --target 200     | tee logs/phase1.log
python dataset.py --self-test --stats --visualize    | tee logs/dataset.log
python train.py --epochs 80                          | tee logs/train.log
python llm_auditor.py --demo                         | tee logs/auditor.log
tensorboard --logdir runs                            # curves + images
```

PowerShell: replace `| tee x` with `| Tee-Object -FilePath x`.

**Low-RAM machines (8 GB):** a 7B model will swap and take minutes per turn;
use `python llm_auditor.py --demo --model qwen2.5:3b` (tool calling still
works) or point `--base-url/--model/--api-key` at a hosted OpenAI-compatible
API.

| Stage | CPU (i5/i7 laptop) | GPU (GTX 1650+) |
|---|---|---|
| scrape 200 images | ~10 min (polite 0.6 s delay) | same |
| annotate (DINO-tiny + SAM-base) | ~25 min | ~3 min |
| train 80 epochs @ 320 px | ~60 min | ~8 min |
| auditor demo (qwen2.5:7b) | ~5 min | ~2 min |

Every stage is idempotent: re-running skips finished work, and a committed
`data/manifest.json` makes the scraper re-download *exactly* the same files.

---

## 3. Phase 1 — collection and zero-shot annotation

### 3.1 Browser automation
* **Source: Wikimedia Commons.** Every file is openly licensed and carries an
  author, so the dataset is legally reusable and **each COCO image records its
  license, author and source page** (`licenses[]`, `image.license`,
  `image.flickr_url`, `image.author`). Google/Bing image results are neither
  licensed nor stable.
* Playwright (headless Edge/Chromium) runs a **BFS over the category tree**
  (`Industrial robots`, `Robotic arms`, `Welding robots`, `KUKA/ABB/Fanuc
  robots`, `People with industrial robots`, …, depth ≤ 2), reads each gallery
  page from the DOM, follows pagination, and skips off-topic sub-categories
  (AGVs, teach pendants, software screenshots).
* **High-resolution filter:** original min side ≥ 1000 px (parsed from the
  gallery caption). Downloads request a 1600 px rendition (Commons serves its
  nearest standard size, typically 1920 px) through the same browser context.
  Off-topic titles (humanoids, drones, diagrams, logos, toys) are skipped.
* **Dedup:** exact (Commons SHA-1) and near-duplicate (64-bit dHash, Hamming
  ≤ 6) — Commons often hosts crops and re-uploads of the same photo.
* Images are re-encoded once, so the pixel size stored in COCO is exactly what
  every later stage decodes (EXIF-rotation mismatches are impossible).

### 3.2 Auto-labelling
* **Grounding DINO** (`IDEA-Research/grounding-dino-tiny`) with the prompt
  `robotic arm . robot gripper . person .` (box ≥ 0.35, text ≥ 0.25).
  Merged phrase spans (e.g. *"robotic arm robot gripper"*) are mapped back to
  the longest contained class phrase; class-wise NMS at IoU 0.5.
* **SAM** (`facebook/sam-vit-base`) receives all boxes of an image in **one
  forward pass** and returns a mask per box.
* **Box refinement rule:** if IoU(DINO box, tight box of SAM mask) ≥ 0.7 the
  two models agree and the tighter mask extent becomes the COCO `bbox`;
  otherwise the detector box is kept. Every annotation stores its provenance:
  `score`, `mask_quality`, `mask_box_iou`, `box_source`, `det_bbox` — extra
  keys are allowed by COCO and power the auditor's quality checks.

### 3.3 COCO correctness
* `iscrowd = 0` annotations use **polygons** (COCO spec; RLE is for crowds).
* OpenCV contours are pixel *centres*; COCO coordinates are pixel *edges*, so
  vertices are shifted by **+0.5 px**.
* `area` is the **polygon area** computed by pycocotools (not `w·h`), exactly
  how COCOeval buckets small/medium/large objects.
* **Stratified image-level split** (80/20, seed 42), stratified on the rarest
  class in each image so rare classes appear in both splits and no scene
  leaks across splits.

### 3.4 Validation gate (`python collect_and_annotate.py validate`)
Custom validator, then an independent pycocotools load; Phase 2 should not
start unless it exits 0. Checks: required keys and types (bools rejected as
ints), unique ids, referential integrity (image/category/license), stored
image size == decoded file size, box inside the image with positive size,
polygon well-formedness (≥ 3 points, even length), `area` == polygon area
(±2 %), `iscrowd` ∈ {0,1}.

Verified against a deliberately corrupted file — every injected defect is caught
and the clean file passes:

```text
11 violations caught:
 - image 1: stored size != decoded size
 - annotation 1: bbox [284.0, 604.0, 99999, 407.0] outside image 10x1600
 - annotation 2: unknown category 42
 - annotation 3: area 1.0 != polygon area 0.0
 - annotation 4: polygon needs >=3 (x, y) pairs
 - duplicate annotation id 6
 - annotation 7: missing 'iscrowd'
 ...
clean file errors: 0
```

### 3.5 OpenCV preprocessing (`dataset.py`)
All geometry is **one 3×3 matrix**:

```
M = L · T(c + t) · R(θ)·S(s) · Shear(φ) · Flip · T(−c)
```

`L` is the aspect-preserving letterbox into 320×320. Consequences:

1. **The image is resampled once** (`cv2.warpAffine`) — no stacked
   interpolation blur, and boxes/masks see the identical transform.
2. **Half-pixel convention.** `M` is built in COCO edge coordinates; OpenCV
   samples pixel centres, so it receives `T(−½)·M·T(+½)`. Omitting this shifts
   labels by up to ½·(s−1) px — invisible in demos, measurable in AP75.
3. **Boxes under rotation/shear are taken from the warped mask** (tight box),
   because the box of 4 rotated corners over-inflates every rotated object.
   Corner transformation is kept only as a fallback for mask-less labels.
4. **Visibility filter:** an instance is dropped when
   `visible_mask_area / (original_mask_area · |det A|) < 0.25` — Jacobian-correct
   for scaling, so zoom-in augmentation does not falsely "lose" objects.
5. Photometric HSV jitter is applied after the warp (geometry-neutral).
   Normalisation uses per-channel mean/std computed on the **training split
   only** (`data/channel_stats.json`, no val leakage).
6. Each sample returns `inv_matrix` so predictions map back to original image
   coordinates for COCO evaluation.

`python dataset.py --self-test` — property tests (verified output):

```text
[PASS] affine round trip (max err 5.97e-13 px)
[PASS] letterbox box mapping [ 80. 120. 240. 200.]
[PASS] hflip edge convention [ 90.   0. 100.  10.]
[PASS] mask vs box agreement (no rotation) (max dev 1.021 px, bound 1.125 px)
[PASS] 90deg rotation mask=[ 59.  20. 160.  61.] analytic=[ 60.  20. 160.  60.]
[PASS] mask box contained in corner box
[PASS] visibility filter drops 17%-visible box

7/7 geometry tests passed
```

The 1.125 px bound is derived, not tuned: ½ px output-grid quantisation +
(½ px polygon rasterisation + ½ px nearest-neighbour lookup) × total scale.

`python dataset.py --visualize` → `docs/augmentations.jpg` (letterbox vs four
random augmentations, boxes + masks overlaid).

---

## 4. Phase 2 — custom CNN, manual training loop, tracking

### 4.1 `RoboNet` (4.55 M parameters, no pretrained weights, no torchvision)

| Stage | Output stride | Channels | Blocks |
|---|---|---|---|
| Stem: 3×3 s2 → 3×3 | 2 | 32 | 2 conv |
| Stage 1 | 4 | 64 | 2 residual |
| Stage 2 | 8 | 128 | 2 residual |
| Stage 3 | 16 | 192 | 2 residual |
| Stage 4 (last block dilated ×2) | 32 | 256 | 2 residual |
| FPN-lite top-down neck | 4 | 96 | lateral 1×1 + upsample-add + 3×3 |
| Heads: heatmap (3) · log-size (2) · offset (2) | 4 | 64 → out | 3×3 + 1×1 |

```text
$ python train.py --analyze
parameters: 4,548,423
output shapes: {'heatmap': (1, 3, 80, 80), 'size': (1, 2, 80, 80), 'offset': (1, 2, 80, 80)}
empirical receptive field of one output cell: 320px (input 320px)
```

**Why these choices**

* **Anchor-free centre detection (CenterNet-style).** With ~200 images there
  is not enough data to tune anchor sizes/ratios; a centre heatmap plus size
  regression has no anchor hyper-parameters and needs no NMS at inference
  (a 3×3 max-pool picks peaks).
* **Depth: 4 stages to stride 32.** Robot arms often fill 30–90 % of the frame;
  the network must see the whole object to place one centre. The receptive
  field was **measured** (gradient of one output cell w.r.t. the input): it
  covers the full 320 px input.
* **3×3 kernels everywhere.** Two stacked 3×3 convs see 5×5 with 28 % fewer
  weights than one 5×5 and an extra non-linearity; large kernels overfit on
  small data. The one exception is **dilation 2 in the last block** — it widens
  context at zero parameter cost where resolution is already low.
* **Residual skip connections** (identity, 1×1 projection when shape changes)
  keep gradients flowing through the 18 stacked 3×3 conv layers trained from
  scratch. The last
  norm in each block is **zero-initialised**, so every block starts as an
  identity map — a well-known trick for stable from-scratch training.
* **GroupNorm instead of BatchNorm.** Batches are 8–16 images; BatchNorm
  statistics are noisy at that size, GroupNorm is batch-independent and behaves
  identically in train and eval.
* **Squeeze-and-Excitation** in each block: cheap global context ("is there a
  robot cell in this image?") that re-weights channels.
* **FPN neck to stride 4.** Grippers are small; a stride-4 output (80×80) keeps
  them separable, while the top-down path injects stride-32 semantics.
* **Focal-loss prior.** The heatmap bias starts at −log((1−π)/π), π = 0.01, so
  the first steps are not dominated by 6 400 background cells per class.

### 4.2 Custom loss (`DetectionLoss`)

```
L = 1.0·L_focal + 2.0·L_GIoU + 1.0·L_offset + 0.1·L_logsize
```

* **L_focal** — penalty-reduced focal loss on Gaussian centre heatmaps
  (α = 2, β = 4). The Gaussian radius per object is the CornerNet radius that
  keeps IoU ≥ 0.7 (closed-form solution of three quadratics), so near-misses
  are penalised less. Computed with `logsigmoid` for numerical stability, and
  **class-balanced** with √(inverse-frequency) weights, normalised to mean 1.
* **L_GIoU** — boxes are decoded at the true centres
  (`centre + predicted offset`, `exp(log-size)·stride`) and compared with GIoU,
  which is scale-invariant and still gives a gradient when boxes do not overlap.
* **L_offset** — L1 on the sub-pixel centre offset lost by the stride-4 grid.
* **L_logsize** — small L1 on log-size; stabilises the first epochs before
  GIoU becomes informative.

### 4.3 Manual training loop — gradient and device correctness

* `model.train()` / `model.eval()` + `torch.no_grad()` for validation.
* Explicit device placement of images **and** every encoded target tensor
  (`non_blocking=True`); targets are encoded on CPU in the loader process.
* AMP (`torch.autocast` + `GradScaler`) only on CUDA, **only around the
  forward pass** — the loss is computed in fp32.
* `optimizer.zero_grad(set_to_none=True)` → `scaler.scale(loss).backward()` →
  **`scaler.unscale_()` before `clip_grad_norm_`** (clipping scaled gradients
  is a classic AMP bug) → step skipped if the gradient norm is non-finite.
* **Gradient-flow check** on the first step: training aborts if any trainable
  tensor received no gradient (catches detached branches / unused heads).
* AdamW with **no weight decay on norm scales and biases**.
* **LR schedule:** linear warmup (3 epochs) → cosine decay to 5 %, stepped
  **per iteration** via `LambdaLR`.
* **Early stopping** on validation AP50 (patience 15, min Δ 0.001); the best
  checkpoint is restored and re-evaluated at the end.
* **Reproducibility:** seeded Python/NumPy/Torch, deterministic algorithms,
  seeded `DataLoader` generator and per-worker augmentation streams; every run
  saves `config.json`, `environment.json`, and checkpoints containing model,
  optimizer, scheduler, scaler, early-stopping state **and RNG states**
  (`--resume runs/<run>/last.pt` continues bit-for-bit).
* **Sanity check:** `python train.py --overfit-batch` must drive the loss
  towards zero on one fixed batch — proves model, targets and loss are wired
  correctly before any real training. Verified output (CPU, batch 8):

  ```text
  overfit step   0 | total 7.0610 | heat 3.4822 | giou 0.9729 | grad 39.44
  overfit step  50 | total 1.4916 | heat 0.6195 | giou 0.3246 | grad 20.66
  overfit step 100 | total 0.5535 | heat 0.1015 | giou 0.1568 | grad 20.42
  overfit step 149 | total 0.3513 | heat 0.0240 | giou 0.1383 | grad 23.54
  ```

  Re-running gives the identical step-0 numbers — the seeding is deterministic.

**Evaluation:** real COCO mAP (pycocotools `COCOeval`) on the validation split
every epoch, after mapping predictions back to original-image coordinates with
the inverse letterbox matrix. Reports AP, AP50, AP75, AR100 and per-class AP50.

### 4.4 Experiment tracking (TensorBoard)
* `train_step/*` — every loss term, learning rate, gradient norm (per step).
* `loss/*` — train vs val per epoch; `metrics/*` — AP, AP50, AP75, AR100,
  per-class AP50.
* **`train/augmented_samples`** — the first augmented batch of **every epoch**
  with its ground-truth boxes.
* **`val/predictions`** — decoded predictions on validation images every epoch.
* Weight and gradient histograms of the heads / last stage every 10 epochs.
* `outputs/training_metrics.jsonl` + `training_summary.json` — the log the
  auditor ingests; `docs/training_curves.png` — loss / AP / LR plots.

---

## 5. Phase 3 — agentic RAG data auditor

### 5.1 Ingestion and chunking
Raw JSON split into fixed-size windows produces chunks that cut an annotation
in half and cannot be cited. Instead the auditor builds **semantic chunks**:

| Chunk type | One per | Content |
|---|---|---|
| `overview` | dataset | counts, splits, detector/segmenter, thresholds, licenses |
| `category-*` | class | instances, size distribution, score stats, smallest boxes |
| `image-*` | image | source, author, license, split, every annotation with area, % of image, score, mask IoU |
| `epochs-*` | 5 epochs | losses, AP, per-class AP, LR, best-epoch markers |
| `training-summary` | run | stop reason, best checkpoint metrics |

### 5.2 Retrieval
* Embeddings: `nomic-embed-text` through the OpenAI-compatible API, with the
  model's `search_document:` / `search_query:` task prefixes (or an offline
  hashing embedder: `--embedder hash`).
* **Vector store:** normalised numpy matrix + cosine similarity, persisted in
  `.audit_index/` and keyed by a fingerprint of the source files — the index
  rebuilds automatically when the dataset or log changes.
* **Hybrid search:** dense ranking + BM25 ranking fused with **Reciprocal Rank
  Fusion**. Structured data is full of exact tokens (`robot_0042.jpg`,
  `gripper`, epoch numbers) that pure embeddings blur.

### 5.3 Tools (function calling)
All tools parse the COCO JSON themselves — areas are recomputed (`w·h` for
boxes, **shoelace formula** for polygons), not read from the file.

| Tool | Answers |
|---|---|
| `compute_area_statistics` | box/mask area distribution per class, mask fill ratio |
| `find_small_boxes` | tiny boxes by an absolute rule (< 0.5 % of image) **and** a per-class IQR outlier rule on log-area |
| `analyze_class_balance` | counts, imbalance ratio, normalised entropy, loss weights, train/val total-variation shift |
| `detect_annotation_anomalies` | low confidence, box/mask disagreement, duplicates, extreme aspect, out-of-bounds, area mismatch, empty images |
| `summarize_training` | best epoch, stop reason, loss gap, val-loss slope, overfitting signal, per-class AP |
| `search_knowledge_base` | extra retrieval the agent can request mid-reasoning |

### 5.4 Agent loop and grounding
1. The question is pre-grounded with the top-6 hybrid-retrieved chunks.
2. The LLM (`qwen2.5:7b` via Ollama by default; any OpenAI-compatible model via
   `--base-url/--model`) may call tools repeatedly (≤ 6 steps); results go back
   as `tool` messages.
3. The system prompt forbids mental arithmetic ("call the tool"), and requires
   `[doc:<id>]` / `[tool:<name>]` citations on every claim.
4. **Grounding check:** after answering, every citation is verified against the
   chunks actually retrieved and the tools actually called; invalid citations
   are reported.

```bash
python llm_auditor.py --demo                      # 6 scripted scenarios
python llm_auditor.py --query "Which class is the detector worst at?"
python llm_auditor.py --interactive
python llm_auditor.py --tool find_small_boxes --args "{\"limit\": 5}"   # no LLM
```

The demo exercises **five distinct tool-call scenarios** (small boxes, class
balance, area statistics, label anomalies, training analysis) plus one pure
retrieval question (image provenance), and prints a scenario checklist. The
full transcript is saved to `outputs/audit_demo.md`.

---

## 6. End-to-end demo run (logged outputs)

> Produced by the commands in §2 on the real dataset. Full logs in `logs/`,
> transcript in [`outputs/audit_demo.md`](outputs/audit_demo.md).

| Metric | Value |
|---|---|
| Images scraped (kept / candidates) | _see `logs/phase1.log`_ |
| Annotations (robotic_arm / gripper / person) | _see `logs/phase1.log`_ |
| COCO validation | _VALID for all, train, val_ |
| Best epoch / stop reason | _`outputs/training_summary.json`_ |
| Val AP50 · AP@[.5:.95] | _`outputs/training_summary.json`_ |
| Auditor scenarios passed | _`logs/auditor.log`_ |

**Annotated samples** — `docs/annotated_samples.jpg`
![annotated samples](docs/annotated_samples.jpg)

**Augmentation pipeline** — `docs/augmentations.jpg`
![augmentations](docs/augmentations.jpg)

**Training curves** — `docs/training_curves.png`
![training curves](docs/training_curves.png)

**Validation predictions** — `docs/val_predictions.jpg`
![validation predictions](docs/val_predictions.jpg)

---

## 7. Repository layout after a run

```
collect_and_annotate.py  dataset.py  train.py  llm_auditor.py
requirements.txt  README.md
data/
  manifest.json            # exact source files, URLs, licenses, hashes
  channel_stats.json       # train-split RGB mean/std
  annotations/instances_{all,train,val}.json
  images/                  # git-ignored, restored from manifest
runs/<run>/                # TensorBoard events, config, environment, metrics
outputs/                   # training_metrics.jsonl, training_summary.json, audit_demo.md
docs/                      # figures used in this README
logs/                      # console logs of the demo run
```

## 8. Limitations and next steps
* Zero-shot labels are noisy: DINO under-detects grippers seen edge-on and can
  box a whole robot cell. The auditor's anomaly report is the intended triage
  list; a human pass over the flagged ~10–20 % would be the next step.
* ~200 images is small for from-scratch training — expect modest AP, strongest
  on the large `robotic_arm` class. More data (or self-training on
  high-confidence predictions) is the obvious lever.
* The detector is evaluated against auto-labels, so AP measures agreement with
  the foundation models, not with human ground truth.
* Small local LLMs (3B) sometimes answer a statistical question from the
  retrieved context instead of calling the tool, and may cite a tool they did
  not call. The grounding check reports exactly that (e.g. `0/3 citations
  valid`), and the agent nudges the model once towards the right tool; 7B+ or
  hosted models follow the tool protocol reliably.
# augle-ai-assessment
