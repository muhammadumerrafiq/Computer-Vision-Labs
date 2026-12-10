# Computer Vision – Final Lab Assessment
## Multi-Scale Ulcer Localization and Detection Under Specular Reflections

**Name:** Muhammad Umer Rafiq (FA23-BAI-013)
**Subject:** Introduction to Computer Vision
**Teacher:** Dr. Jamal Hussain Shah
**Campus:** COMSATS University Islamabad, Wah Campus
**Date:** 10-Dec-2026
**Notebook:** `Ulcer_Detection.ipynb` (run on Google Colab, Tesla T4 GPU)

This file explains every output of the notebook, stage by stage, and then gives the final comparison table and the answers to the three analytical questions.

---

## 0. Read this first (important notes)

1. **The notebook ran in DEMO MODE.** `DATA_YAML = None`, so no real ulcer dataset was loaded and the notebook generated its own *synthetic* ulcer images (mucosa-like texture, yellow-white ulcers with red rim, bright glare spots). The notebook itself prints `⚠️ DEMO MODE` and the last line of the benchmark says `DEMO (synthetic) DATA`. So all numbers below show how the three methods behave on this synthetic data. They are **not** real clinical results.
2. **The test set is small:** 40 images and 126 ulcer boxes. One run, seed 42. Small differences between YOLOv8 and RT-DETR should not be over-read.
3. **Two different evaluators are used in the notebook.** The training logs (Ultralytics) are measured on the *validation* split. The final benchmark table uses `pycocotools` on the *test* split. They give different numbers for the same model (for example YOLOv8 mAP@0.50:0.95 is 0.884 on val in the training log but 0.7007 on test in the benchmark), so do not mix them.
4. **One correction in the notebook's own Q1 answer** (cell 10). It says *"Lowering the threshold keeps B but lets duplicate boxes through… raising it does the opposite."* This is the wrong way round. NMS removes boxes with IoU **greater** than the threshold, so **raising** the threshold (e.g. 0.7) keeps more neighbouring boxes (but also more duplicates) and **lowering** it (e.g. 0.3) removes more. The Word file already uses the correct version.

---

## 1. Environment (cell 3)

| Item | Value |
|---|---|
| Ultralytics | 8.4.231 |
| PyTorch | 2.14.1 + CUDA 13.0 |
| Device | GPU 0 – Tesla T4 (14,913 MiB) |
| Python | 3.13 |
| Work folder | `/content/cv_ulcer_work` |
| Seed | 42 |

### Main settings (`CFG`)

| Setting | Value | Meaning |
|---|---|---|
| `IMG_SIZE` | 640 | input size for YOLO / RT-DETR |
| `EPOCHS_CNN`, `EPOCHS_DETR` | 60, 60 | training epochs |
| `PATIENCE` | 20 | early-stopping patience |
| `CNN_WEIGHTS` / `DETR_WEIGHTS` | `yolov8s.pt` / `rtdetr-l.pt` | pretrained models |
| `USE_P2_HEAD` | False | no extra stride-4 head, YOLO uses P3, P4, P5 |
| `COPY_PASTE_IMAGES` | 200 | offline copy-paste images added |
| `WIN`, `CELL` | 48, 8 | sliding window size and HOG cell size |
| `PYR_SCALES` | 2.0, 1.5, 1.0, 0.7, 0.5, 0.35, 0.25, 0.18 | image pyramid |
| `SVM_C` | 0.05 | LinearSVC regularisation |
| `CLS_NMS_IOU` | 0.30 | NMS threshold of the classical detector |
| `CONF_OP` | 0.25 | confidence threshold used for YOLO / RT-DETR operating point |
| `MATCH_IOU` / `NMS_IOU` | 0.50 / 0.50 | TP matching and NMS threshold |
| `GLARE_V`, `GLARE_S` | 235, 45 | glare = HSV value ≥ 235 and saturation ≤ 45 |
| `GLARE_FP_FRAC` | 0.05 | a false positive is a "glare FP" if ≥ 5 % of its box is glare |

---

## 2. Dataset (cells 5 – 12)

Because no dataset was given, `make_synthetic_dataset()` created 512×512 images with the three traps built in on purpose:

* **Tiny ulcers** (< 32×32 px)
* **Specular glare** (2–8 bright desaturated blobs per image)
* **Clustered / overlapping ulcers** (~35 % of images)

### Split sizes (cell 9)

| Split | Images | Boxes |
|---|---|---|
| train | 160 | 532 |
| val | 40 | 134 |
| test | 40 | 126 |

Only one class: `ulcer`.

### Box size buckets (cell 11, COCO rule: small < 32², medium 32²–96², large ≥ 96²)

| Split | Large | Medium | Small | Small % |
|---|---|---|---|---|
| test | 38 | 51 | 37 | 29.4 |
| train | 152 | 239 | 141 | 26.5 |
| val | 30 | 67 | 37 | 27.6 |

* About 26–29 % of ulcers are tiny, which matches the "roughly 25 %" in the assignment.
* **21 out of 40 test images (52.5 %)** contain clustered or touching ulcers.
* Mean glare coverage on test images is only **0.41 % of pixels** (but the glare spots look just like pale ulcer bases).

### Figures from this part

* **`eda.png` (cell 11):** left = histogram of ulcer size (√area). Many boxes sit near 20–30 px, just left of the 32 px line, and a long tail goes up to ~185 px. Right = glare per test image. Most images have 0.1–0.6 % glare, the worst one is about 1.1 %.
* **`samples.png` (cell 12):** four training images, green = ground truth ulcers, cyan outline = detected glare. It shows that glare blobs look like small pale ulcers.

---

## 3. Evaluation protocol (cell 14)

Same for all three detectors:

* **mAP@0.50, mAP@0.50:0.95, AP_small / AP_medium / AP_large** from official `pycocotools` on the test split.
* **Operating point:** at a fixed confidence (0.25 for YOLO / RT-DETR, SVM score 0 for classical) the predictions are matched to ground truth at IoU ≥ 0.50 and TP, FP, FN, precision, recall and FP per image are counted.
* **Glare FP:** a false positive whose box has ≥ 5 % glare pixels.
* **FPS:** end-to-end, batch size 1, on the first 30 test images.

---

## 4. Stage 1 – Classical detector (HOG + LBP + Colour → Linear SVM, sliding window)

### 4.1 Design (cells 16 – 17)

* Window 48×48 px. Descriptor length **964** = HOG 900 + LBP 40 + colour histogram 24.
* At scale 1 one test image has **3,481 windows**, computing the dense features took 0.18 s.
* Training patches: **1,596 positives**, **1,280 negatives from healthy tissue**, **526 negatives centred on glare**.
* Training patch accuracy = **1.0**. A perfect training score together with very poor test precision (below) means the SVM overfits the cropped patches and does not carry over to dense sliding-window scoring.

### 4.2 Baseline result before hard negative mining (cell 18)

| Metric | Value |
|---|---|
| mAP@0.50 | 0.6242 |
| mAP@0.50:0.95 | 0.1809 |
| AP_small / AP_medium / AP_large | 0.1647 / 0.1549 / 0.2292 |
| Precision | 0.0343 |
| Recall | 0.8571 |
| FP per image | 76.05 |
| Glare-induced FP | **146** |
| FPS | 0.48 |

So the baseline finds most ulcers (recall 0.857) but also outputs about 76 wrong boxes in every image.

### 4.3 One round of Hard Negative Mining (cell 20)

* The baseline SVM was run over **100 training images**, windows with score > 0 and IoU < 0.3 with every ground truth were taken as hard negatives (max 30 per image).
* **2,981 hard negatives** were mined, **110** of them on glare. This took 205.3 s.
* The SVM was retrained once with these added to the negatives.

| | TP | FP | Glare FP | FN | Precision | Recall | FP / image | mAP@.50 | mAP@.50:.95 | AP_small | FPS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Before HNM | 108 | 3042 | 146 | 18 | 0.0343 | 0.8571 | 76.05 | 0.6242 | 0.1809 | 0.1647 | 0.48 |
| After 1× HNM | 99 | 1613 | 121 | 27 | 0.0578 | 0.7857 | 40.33 | 0.6629 | 0.2645 | 0.2500 | 0.49 |

What changed:

* **Glare FPs: 146 → 121** (25 fewer, −17 %). This is the number the assignment asks for.
* **Total FPs: 3042 → 1613** (−47 %), FP per image 76.05 → 40.33.
* **Precision 0.034 → 0.058** (still very low).
* **Price paid:** TP dropped 108 → 99 and FN rose 18 → 27, so recall fell 0.857 → 0.786.
* mAP improved (0.181 → 0.265 for mAP@.50:.95) and AP_small rose 0.165 → 0.250.
* Glare is only a small part of all FPs (4.8 % before, 7.5 % after). The share went up because the other FPs dropped faster. Most classical false positives come from ordinary tissue, vessels and the ulcer rims themselves, not only from glare.

**Figure `stage1_hnm.png` (cell 21):** left = bar chart of glare FP and other FP before/after. Right = precision and recall before/after.

---

## 5. Stage 2 – Deep CNN detector: YOLOv8s

### 5.1 Setup (cells 23 – 24)

* Offline **copy-paste** of small ulcers: 200 new images, so training set = 160 + 200 = **360 images**.
* Augmentation: mosaic 1.0 (turned off for the last 10 epochs), multi-scale training (0.25), scale 0.5, rotation ±10°, flips, small HSV change (hue only 0.005 so the ulcer colour stays).
* Model: YOLOv8s, **11,135,987 parameters, 28.6 GFLOPs**, CSP backbone + PAN-FPN neck, loss = CIoU + DFL (box) and BCE (class).
* Pretrained weights transferred: 349 / 355 items.
* **Training time: 6.5 minutes.**
* Final check of the best weights on the **validation** split (Ultralytics): precision 0.992, recall 0.955, mAP@.50 0.956, mAP@.50:.95 0.884. Speed 0.3 ms pre, 5.2 ms inference, 0.2 ms post per image.

### 5.2 Training curves (cell 25, `curves_cnn_yolo.png`)

* **box loss, cls loss, dfl loss** all go down. Train box loss ends around 0.45, cls loss around 0.3, dfl around 0.85.
* The **validation curves are very noisy for the first ~17 epochs** (box loss jumps between 1.0 and 1.6, cls loss spikes to about 4 at epochs 16–17, validation mAP@.50:.95 falls to about 0.3). After epoch ~18 everything becomes smooth and validation mAP@.50 stays near 0.95.
* Train and validation losses end close together, so there is no strong overfitting.

### 5.3 Test result (cell 26)

| Metric | Value |
|---|---|
| mAP@0.50 | **0.9491** |
| mAP@0.50:0.95 | **0.7007** |
| AP_small | **0.6942** |
| AP_medium | 0.6761 |
| AP_large | **0.7475** |
| FP per image | 0.025 (1 FP in 40 images) |
| Glare FP | 0 |
| Precision / Recall | 0.9916 / 0.9365 |
| FPS | 71.46 |

**Small vs large (assignment constraint):** AP_small = 0.694 and AP_large = 0.748. The gap is only 0.053, so the FPN neck, mosaic and copy-paste kept the tiny lesions alive. (AP_medium is a bit lower than AP_small. That is odd and is probably because many medium ulcers are in clusters and overlap with larger ones, and only 51 boxes are in that bucket.)

---

## 6. Stage 3 – Vision Transformer detector: RT-DETR-L

### 6.1 Setup (cell 28)

* RT-DETR-L: **32,808,131 parameters, 109.9 GFLOPs** (about 3× the parameters and 3.8× the FLOPs of YOLOv8s), 300 object queries, Hungarian matching, no anchors, no NMS.
* Same augmented data as YOLO. AdamW, lr 1e-4, weight decay 1e-4, 3 warm-up epochs, batch 8.
* Pretrained weights transferred: 926 / 941 items.
* **Training time: 35.0 minutes** (5.4× longer than YOLOv8s).
* Final check on **validation**: precision 0.941, recall 0.888, mAP@.50 0.920, mAP@.50:.95 0.758. Speed 2.2 ms pre, 31.2 ms inference, 0.4 ms post.

### 6.2 Training curves (cell 28, `curves_detr_rtdetr.png`)

* cls loss (varifocal), GIoU loss and L1 loss all fall. GIoU loss drops very fast in the first ~10 epochs (1.75 → 0.3), cls loss comes down slowly and has bumps around epochs 36–42.
* Validation mAP stays **very low (about 0.1) for the first ~20 epochs** and only then rises, with a dip near epoch 38–40, then it settles around 0.93 (mAP@.50) and 0.72–0.76 (mAP@.50:.95). This is the typical slow start of DETR-style models on small data.

### 6.3 Test result (cell 29)

| Metric | Value |
|---|---|
| mAP@0.50 | 0.8891 |
| mAP@0.50:0.95 | **0.7266** |
| AP_small | 0.6829 |
| AP_medium | 0.7147 |
| AP_large | 0.8315 |
| FP per image | 1.55 (62 FPs) |
| Glare FP | 4 |
| Precision / Recall | 0.6457 / 0.8968 |
| FPS | 21.62 |

AP_small (0.683) is clearly lower than AP_large (0.832): gap 0.149, about three times the gap of YOLOv8s. So RT-DETR is the weaker one on tiny ulcers here.

### 6.4 Convergence and box-regression stability (cell 31, `stage3_convergence.png`)

| | YOLOv8 (CNN) | RT-DETR (ViT) |
|---|---|---|
| Best val mAP@.50:.95 | 0.8850 | 0.7588 |
| Best epoch | 54 | 49 |
| **Epochs to reach 90 % of best** | **18** | **39** |
| Mean abs. change of mAP per epoch | 0.0445 | 0.0458 |
| Val box-loss variation, last 10 epochs (CV) | **0.0282** | 0.0430 |
| IoU of true positives with GT (mean) | 0.8548 | **0.8974** |
| IoU of true positives with GT (std) | **0.0524** | 0.0697 |

How to read it:

* **Convergence:** YOLOv8 is about 2× faster (18 vs 39 epochs to 90 % of its best).
* **Stability:** YOLOv8's loss is a little steadier at the end (CV 0.028 vs 0.043) and its box quality is more consistent (std 0.052 vs 0.070).
* **Accuracy of the boxes:** RT-DETR's true-positive boxes fit the ground truth tighter on average (IoU 0.897 vs 0.855). This is why RT-DETR has the higher mAP@.50:.95 (0.727 vs 0.701), while YOLOv8 wins at mAP@.50 (0.949 vs 0.889) because it makes far fewer false positives and misses.
* The mAP curves of both models are noisy (mean abs change is nearly equal, 0.0445 vs 0.0458).
* The middle panel of the figure normalises box loss by its first epoch (different loss types, so only the shape can be compared).

### 6.5 Side-by-side on 4 hard test images (cell 33, `stage3_side_by_side.png`)

Colours: green dashed = ground truth, blue = TP, red = FP, magenta = glare FP, yellow dotted = missed ulcer. Confidence 0.25. Two clustered images and two heavy-glare images were selected automatically.

| Test image | Hardness | YOLOv8 + NMS | RT-DETR (no NMS) |
|---|---|---|---|
| img 39 | 7 clustered pairs, glare 1.1 % | TP 5, FP 0, FN 2 | TP 5, FP 0, FN 2 |
| img 7 | 7 clustered pairs, glare 0.2 % | TP 3, FP 0, FN 3 | TP 3, FP 1, FN 3 |
| img 18 | 3 clustered pairs, glare 0.9 % | TP 4, FP 0, FN 0 | TP 4, FP 2 (1 glare), FN 0 |
| img 10 | 0 clustered pairs, glare 0.9 % | TP 3, FP 0, FN 0 | TP 3, FP 0, FN 0 |

What I notice:

* On the two most clustered images **both detectors miss the same ulcers** – the small ones that sit *inside* a large ulcer (yellow dotted boxes). These are not NMS casualties (a small box inside a big box has a low IoU with it); the network simply does not see them as separate objects.
* So in this experiment RT-DETR's "no NMS" advantage did not show up as extra detections. It only added a few extra false boxes (one of them on glare in img 18).
* Both detectors handle neighbouring ulcers that are only touching (img 18) and isolated ulcers with glare nearby (img 10) correctly.

---

## 7. Stage 4 – Handwritten IoU, GIoU and NMS (cells 34 – 37)

### 7.1 Formulas

* Intersection: x_L = max(x1ᴬ, x1ᴮ), y_T = max(y1ᴬ, y1ᴮ), x_R = min(x2ᴬ, x2ᴮ), y_B = min(y2ᴬ, y2ᴮ); |A∩B| = max(0, x_R − x_L) × max(0, y_B − y_T)
* IoU = |A∩B| / (|A| + |B| − |A∩B|)
* C = smallest box that encloses A and B; **GIoU = IoU − (|C| − |A∪B|) / |C|**
* Greedy NMS: sort by score, keep the best, remove every box with IoU **> 0.50** with it, repeat.

### 7.2 Worked example (cell 35)

| Box | x1 | y1 | x2 | y2 | Score | Area |
|---|---|---|---|---|---|---|
| Bgt | 120 | 80 | 220 | 180 | – | 10,000 |
| B1 | 130 | 90 | 230 | 190 | 0.91 | 10,000 |
| B2 | 150 | 100 | 250 | 210 | 0.78 | 11,000 |

**IoU(B1, Bgt)**
1. x_L = 130, y_T = 90, x_R = 220, y_B = 180
2. Intersection = 90 × 90 = 8,100
3. Union = 10,000 + 10,000 − 8,100 = 11,900
4. **IoU = 8,100 / 11,900 = 0.6807**

**GIoU(B1, Bgt)**
1. C = (120, 80, 230, 190), |C| = 110 × 110 = 12,100
2. (12,100 − 11,900) / 12,100 = 0.0165
3. **GIoU = 0.6807 − 0.0165 = 0.6641**

**NMS at 0.50**
1. Sorted: B1 (0.91), B2 (0.78). B1 is kept.
2. IoU(B1, B2): intersection = 80 × 90 = 7,200, union = 10,000 + 11,000 − 7,200 = 13,800, so IoU = 0.5217.
3. 0.5217 > 0.50, so **B2 is suppressed**. Survivor: **{B1}**.

(For reference IoU(B2, Bgt) = 5,600 / 15,400 = 0.3636, so B2 was also the worse box.)

**Code output (cell 35):** torchvision gives IoU = 0.6807, GIoU = 0.6641 and NMS keeps `['B1']`.
`✅ hand calculation == code output` (the `assert` passed).

### 7.3 Same check on real boxes from the test set (cell 37)

Image `test_0006.jpg`. Raw YOLOv8 boxes (NMS almost switched off with `iou=0.95`):

| Box | (x1, y1, x2, y2) | Score |
|---|---|---|
| B1 | (209.5, 199.8, 331.4, 320.6) | 0.904 |
| B2 | (152.6, 154.9, 303.7, 330.6) | 0.889 |
| Bgt | (160.7, 158.8, 295.4, 323.9) | – |

**IoU(B1, Bgt):** intersection = 85.9 × 120.8 = 10,376.7; |B1| = 14,725.5; |Bgt| = 22,239.0; union = 26,587.8 → **IoU = 0.3903**

**GIoU(B1, Bgt):** C = (160.7, 158.8, 331.4, 323.9), |C| = 28,182.6 → GIoU = 0.3903 − (28,182.6 − 26,587.8) / 28,182.6 = **0.3337**

**NMS:** IoU(B1, B2) = 11,379.4 / 29,894.4 = **0.3807**. This is ≤ 0.50, so **both B1 and B2 are kept**. torchvision also keeps `['B1', 'B2']`. `✅ hand calculation == code output`.

My reading of the figure (`stage4_boxes.png`): B1 has the higher score (0.904) but sits on the smaller neighbouring ulcer that overlaps the big one, so it matches the ground truth badly (IoU 0.39). B2 has a slightly lower score (0.889) but covers the big ulcer almost exactly (from the printed coordinates its IoU with Bgt is about 0.84; this value was not printed by the notebook, I calculated it). This is a nice small example of the clustered-ulcer problem: the two boxes are different lesions, NMS at 0.50 keeps both only because IoU = 0.38. A slightly larger overlap (> 0.50) would have deleted one real lesion.

---

## 8. Qualitative failure analysis, all three paradigms (cell 39, `qualitative_all_paradigms.png`)

Four columns (ground truth, classical after HNM, YOLOv8, RT-DETR) on the same four hard images:

| Image | GT | Classical (HNM) | YOLOv8 | RT-DETR |
|---|---|---|---|---|
| 1 (img 39) | 7 | TP 6, FP 66 (glare 4), FN 1 | TP 5, FP 0, FN 2 | TP 5, FP 0, FN 2 |
| 2 (img 7) | 6 | TP 3, FP 39 (glare 0), FN 3 | TP 3, FP 0, FN 3 | TP 3, FP 1, FN 3 |
| 3 (img 18) | 4 | TP 3, FP 29 (glare 5), FN 1 | TP 4, FP 0, FN 0 | TP 4, FP 2 (glare 1), FN 0 |
| 4 (img 10) | 3 | TP 2, FP 61 (glare 10), FN 1 | TP 3, FP 0, FN 0 | TP 3, FP 0, FN 0 |

* The classical detector covers the images with dozens of overlapping red boxes (the greedy NMS with 0.30 only removes part of them) and many magenta glare boxes, especially in image 4 (10 glare FPs).
* YOLOv8 and RT-DETR are clean. The few mistakes are the small ulcers hidden inside big ones (missed) and, for RT-DETR, a couple of extra boxes next to glare.

### Glare false positives on the whole test set (cell 39 table)

| Detector | Glare FP | Total FP | Glare share of FP | Glare FP / image |
|---|---|---|---|---|
| Classical (before HNM) | 146 | 3042 | 0.048 | 3.650 |
| Classical (after HNM) | 121 | 1613 | 0.075 | 3.025 |
| YOLOv8 | 0 | 1 | 0.000 | 0.000 |
| RT-DETR | 4 | 62 | 0.065 | 0.100 |

---

## 9. Final benchmark table (cell 41, test split, 40 images)

| Detector Paradigm | mAP@0.50 | mAP@0.50:0.95 | AP_small | AP_large | False Positives / Image | Inference Speed (FPS) | Glare FP | Precision | Recall |
|---|---|---|---|---|---|---|---|---|---|
| Classical ML (Sliding window + HOG/LBP/Color + SVM, after HNM) | 0.6629 | 0.2645 | 0.2500 | 0.3133 | 40.325 | 0.49 | 121 | 0.0578 | 0.7857 |
| Deep CNN (YOLOv8s) | **0.9491** | 0.7007 | **0.6942** | 0.7475 | **0.025** | **71.46** | 0 | **0.9916** | **0.9365** |
| Vision Transformer (RT-DETR-L) | 0.8891 | **0.7266** | 0.6829 | **0.8315** | 1.550 | 21.62 | 4 | 0.6457 | 0.8968 |

Notes under the table (from the notebook): FP/image is at confidence 0.25 for the deep models and SVM score 0 for the classical one. FPS is end-to-end, batch 1. The classical pipeline is NumPy/scikit-image code that runs on the CPU, while YOLOv8 and RT-DETR ran on the T4 GPU, so the FPS gap is partly a hardware gap and not only a method gap.

**Short summary**

* **Best overall at IoU 0.5 and best speed/precision:** YOLOv8s.
* **Best box quality (strict IoU) and best on large ulcers:** RT-DETR-L, but it needs 5× longer to train, converges later, has more false positives and is 3.3× slower than YOLOv8s.
* **Classical:** fast to understand, but with 40 false boxes per image it is not usable as a screening tool. One HNM round helps (precision +68 % relative, FPs −47 %) but costs recall.

All results were also saved by the notebook to: `results/benchmark.csv`, `results/benchmark.md`, `results/summary.json`, `results/stage1_hard_negative_mining.csv`, `results/stage3_convergence.csv`, `results/glare_fp_summary.csv` and the figures `eda.png`, `samples.png`, `stage1_hnm.png`, `curves_cnn_yolo.png`, `curves_detr_rtdetr.png`, `stage3_convergence.png`, `stage3_side_by_side.png`, `stage4_boxes.png`, `qualitative_all_paradigms.png`.

---

## 10. Answers to the analytical questions

### Q1. The NMS dilemma in clustered ulcers

**Why a fixed NMS threshold deletes real ulcers.**
A CNN detector such as YOLO or Faster R-CNN predicts many overlapping boxes around every object. NMS is the only step that turns them into one box per object: sort by score, keep the best, delete every box whose IoU with it is above the threshold (0.50), and repeat. NMS knows only the score and the overlap. It cannot know whether two boxes are duplicates of one ulcer or boxes of two different ulcers.

For two small ulcers lying next to each other this goes wrong, because small boxes share a large part of their area even after a tiny shift. Example: two 20×20 boxes shifted by 6 px have intersection 14×20 = 280 and union 800 − 280 = 520, so IoU = 0.54 > 0.50. The correct box of the second ulcer gets deleted as a "duplicate" of the first one, which is a false negative. Also the network often outputs a box covering both lesions, which overlaps strongly with both and competes with them.

Changing the threshold does not fix it. Raising it (for example to 0.7) keeps the neighbour, but then duplicate boxes on big isolated ulcers also survive (more FPs). Lowering it (for example to 0.3) removes duplicates, but removes more real neighbours. One global number cannot be right for tiny clustered and large isolated ulcers, and NMS is a hand-made, non-differentiable step that the loss never sees. (Soft-NMS, which only lowers the score of overlapping boxes, is a partial fix.)

**How Hungarian matching removes the problem in DETR / RT-DETR.**
The model outputs a fixed set of N queries (300 in RT-DETR-L), each with one box and one class. During training the Hungarian algorithm finds the **one-to-one** assignment between predictions and ground-truth boxes with the smallest total cost

C = λ_cls · (−p̂) + λ_L1 · ‖b − b̂‖₁ + λ_GIoU · (−GIoU(b, b̂)).

Each ground-truth ulcer gets exactly one query, and all other queries are trained to say "no object". So two adjacent ulcers get two different queries, and a duplicate box for the same ulcer is not matched and is punished by the loss. The self-attention between queries in the decoder lets the queries "see" each other and avoid repeating the same object. At test time the model just outputs the set above a score threshold: **no NMS and no IoU threshold**, so two neighbouring ulcers do not compete for survival.

**What I saw in my own results.** In the Stage 4 real example the two boxes had IoU 0.38, so NMS at 0.50 kept both. In the side-by-side images YOLOv8 + NMS and RT-DETR gave the same TP and FN on the clustered images (img 39 and img 7), and the ulcers both missed were small ones inside large ulcers, which is a small-object feature problem and not an NMS problem. RT-DETR also had more false positives (62 vs 1). So the advantage of set prediction is clear in theory, but on this small synthetic test it was not visible in the numbers.

### Q2. Image pyramid vs Feature Pyramid Network

| | Image pyramid (sliding window + HOG/SVM) | FPN (YOLOv8 / Faster R-CNN) |
|---|---|---|
| Idea | Resize the **image** to many scales and run the same fixed window + feature extractor + classifier at every scale | Run the backbone **once**; take feature maps at strides 4–32, merge them top-down with 1×1 lateral connections, put one head on each level |
| Computation | About Σ s² × cost of one image. My 8 scales (2.0 … 0.18) cost ≈ 4 + 2.25 + 1 + 0.49 + 0.25 + 0.12 + 0.06 + 0.03 ≈ **8.2×** one pass, and the ×2 level alone costs 4×. Plus 3,481 windows per image at scale 1 | About 1 backbone pass + a light neck. Scales are reused from intermediate features. YOLOv8s: 28.6 GFLOPs at 640 px |
| Semantics | Only hand-made low-level features (gradients, texture, colour) and no context, so glare and vessels fool it | High-level semantics are sent down to the high-resolution maps, so even small objects get "what is it" information |
| Tiny ulcers (< 32 px) | Detail is kept by up-scaling the image (a 16 px ulcer is only 2×2 HOG cells at scale 1), but the weak features give many FPs | At stride 32 a 20 px ulcer is < 1 cell and vanishes. The top-down path gives stride 8 (2.5 cells) and an optional P2 head gives stride 4 (5 cells) with strong features |
| My result | AP_small 0.25, 40.3 FP/image, 0.49 FPS (CPU) | AP_small 0.694, 0.025 FP/image, 71.46 FPS (GPU), without the P2 head |
| Main weakness | Expensive and semantically weak | Early strided convolutions still lose some tiny detail |

**Conclusion:** the image pyramid is spatially precise but costly (grows with the number of scales and windows) and semantically weak. FPN gives both spatial detail and semantics in one cheap pass, so it is the better choice for multi-scale and tiny ulcers. (The FPS comparison is partly hardware, CPU vs GPU.)

### Q3. Clinical risk trade-off: false positives vs false negatives

A missed early or malignant ulcer (FN) is much worse than a glare spot that a clinician has to look at again (FP). So the detector should be tuned for **high sensitivity with a limited false-alarm rate**, not for the best F1.

My numbers at the default operating point (conf 0.25; SVM score 0 for classical):

| Detector | Precision | Recall | FP / image | Glare FP |
|---|---|---|---|---|
| Classical before HNM | 0.034 | 0.857 | 76.05 | 146 |
| Classical after HNM | 0.058 | 0.786 | 40.33 | 121 |
| YOLOv8s | 0.992 | 0.937 | 0.025 | 0 |
| RT-DETR-L | 0.646 | 0.897 | 1.55 | 4 |

1. **Choose the confidence threshold on the validation set with a clinical rule, not the default 0.25.** For example: the lowest threshold that gives recall ≥ 0.95 (≥ 0.90 for small ulcers) while keeping FP/image ≤ 1. Report it on a FROC curve (sensitivity vs FP per image). With the default 0.25 neither model reaches 95 % recall (0.937 and 0.897), so the threshold should be lowered. YOLOv8s has a lot of room (0.025 FP/image), RT-DETR is already at 1.55 FP/image and would need the other fixes first. (This is my expectation. I did not test other thresholds.) A size-aware threshold (lower for small boxes) and a two-level output (high score = "ulcer", medium score = "please review") keep sensitivity up without too many alarms.
2. **Focal loss for classification:** FL = −α_t (1 − p_t)^γ log p_t with γ ≈ 2. It reduces the weight of the thousands of easy background locations, so training is driven by the hard cases: faint small ulcers (FN risk) and glare spots (FP risk). Choosing α > 0.5 for the ulcer class makes a miss cost more than a false alarm. (In my notebook YOLOv8 used BCE and RT-DETR used varifocal loss, so focal loss would be a change to try.)
3. **CIoU loss for box regression:** CIoU = 1 − IoU + ρ²(b, b_gt)/c² + αv. It still gives gradient when boxes do not overlap, and the centre-distance term helps tiny boxes converge, so small ulcers pass the IoU 0.5 test more often and fewer are counted as FN. The loss of small boxes can also be up-weighted.
4. **Attack the glare FPs directly:** add glare patches as hard negatives. In my Stage 1 one HNM round cut glare FPs 146 → 121, total FPs 3042 → 1613 and raised precision 0.034 → 0.058, **but recall dropped 0.857 → 0.786 (9 fewer TPs)**. So FP reduction must always be checked against recall. Other options: glare masking / inpainting before detection, cross-polarised imaging, and a glare-ratio rule that lowers the score of a box that is mostly bright desaturated pixels (the same ≥ 5 % rule used here to count glare FPs).
5. **Validate properly:** calibrate the scores (temperature scaling), report sensitivity at a fixed FP/image with confidence intervals, review every FN, and test on real clinical data, because this notebook used synthetic images.

---

## 11. Limitations (honest list)

* Synthetic demo data, 40 test images, single run → the ranking of YOLOv8 vs RT-DETR could change with real data or another seed.
* YOLOv8 and RT-DETR were trained on the same data but with different optimisers and batch sizes (16 vs 8).
* Training logs (val split, Ultralytics) and the benchmark (test split, pycocotools) are different measurements.
* The classical detector was run on CPU, the deep models on GPU.
* TP matching is greedy at IoU 0.5; the "glare FP" label is a simple rule (≥ 5 % glare pixels in the box).
* `USE_P2_HEAD` was False, so the stride-4 head that would help tiny ulcers was not tested.
* To get results that count as "real", set `ROBOFLOW` or `CFG["DATA_YAML"]` to a real ulcer dataset (for example DFUC 2020 or an endoscopy ulcer set in YOLO format) and re-run all cells.
