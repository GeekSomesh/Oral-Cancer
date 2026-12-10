# Oral Cancer Detection from RGB Photos — RED / AMBER / GREEN Triage Model

A person takes an ordinary RGB photo of the mouth, lips or tongue. The model returns one of three research
indicators together with the required response:

| Indicator | Research meaning | Required response |
|---|---|---|
| 🔴 **RED** | Malignant-like pattern / referral flag | Clinical assessment; not a confirmed cancer diagnosis. |
| 🟠 **AMBER** | Poor image or uncertain output | Recapture or request expert review. |
| 🟢 **GREEN** | Lower model score on an accepted image | Does not mean healthy or cancer-free. |

> **Research prototype — not a medical device.** It cannot diagnose or rule out oral cancer. GREEN never means
> healthy or cancer-free.

**Headline result** (638 held-out test photos, never used for training or tuning): ROC-AUC **0.977**
(95% CI 0.966–0.986); only **2.7%** of cancers were called GREEN and **2.4%** of non-cancers were flagged RED.
The cross-validated AUC on the development data is **0.953**, the more realistic figure for new photos of this kind.

**Integrating the model into an application backend?** Read **[BACKEND_INTEGRATION.md](BACKEND_INTEGRATION.md)**.

---

## Contents

1. [What the model predicts](#1-what-the-model-predicts)
2. [Results at a glance](#2-results-at-a-glance)
3. [Datasets](#3-datasets)
4. [Exploratory data analysis (EDA)](#4-exploratory-data-analysis-eda)
5. [How the model is built](#5-how-the-model-is-built)
6. [Evaluation — all metrics](#6-evaluation--all-metrics)
7. [Metric definitions](#7-metric-definitions)
8. [Repository layout and model files](#8-repository-layout-and-model-files)
9. [Installation and usage](#9-installation-and-usage)
10. [Reproducing the training](#10-reproducing-the-training)
11. [Limitations](#11-limitations)
12. [Dataset credits](#12-dataset-credits)

---

## 1. What the model predicts

**Input:** one RGB photo (JPG, PNG, WEBP, AVIF, BMP, TIFF; any size — it is downscaled internally) showing the area
of concern in the mouth, lips or tongue.

**Output:** a RED / AMBER / GREEN indicator, its research meaning and required response, the reason, practical
guidance for the user, a calibrated *malignant-like score* between 0 and 1, and details (image problems, quality
measurements, oral-photo similarity).

Every photo goes through four steps:

```
photo ─► 1. image-quality gate (resolution, exposure, contrast, blur, colour) ──── fail ─► AMBER  "recapture"
      ─► 2. oral-photo check (DINOv2 nearest-neighbour similarity to training photos) ─ fail ─► AMBER  "recapture"
      ─► 3. ensemble of 15 fine-tuned networks:
            ConvNeXt-Tiny 224 px + ConvNeXt-Tiny 384 px + EfficientNetV2-S 224 px, × 5 cross-validation folds,
            each applied to the photo and its mirror image (test-time augmentation) → mean logit
      ─► 4. Platt calibration → malignant-like score p
               p ≥ 0.4178          ─► RED
               0.0522 ≤ p < 0.4178 ─► AMBER  "uncertain output → expert review"
               p < 0.0522          ─► GREEN
```

| Indicator | `reason` | When |
|---|---|---|
| RED | `high_model_score` | accepted photo, score ≥ 0.4178 |
| AMBER | `uncertain_model_output` | accepted photo, score between the two cut-offs |
| AMBER | `poor_image_quality` | the quality gate found a problem (too small, dark, over-exposed, hazy, blurred, grayscale) or the file is truncated |
| AMBER | `not_an_oral_cavity_image` | the photo does not resemble an oral-cavity photo |
| AMBER | `unreadable_image` | the file cannot be decoded as an image |
| GREEN | `low_model_score` | accepted photo, score < 0.0522 |

The two cut-offs were chosen on cross-validated development predictions so that **at most 5% of cancers fall in
GREEN** and **at most 5% of non-cancers are flagged RED** (section 5.8). The score is a calibrated probability for
the mix of photos the model was developed on (about 24% cancer), not a personal cancer risk.

---

## 2. Results at a glance

Scored **once** on the held-out test split through the complete pipeline (quality gate + oral-photo check +
ensemble + thresholds). Full report: [`reports/RESULTS.md`](reports/RESULTS.md) and
[`reports/test_metrics.json`](reports/test_metrics.json).

| Metric (638 test photos: 148 cancer, 490 non-cancer) | Value |
|---|---|
| ROC-AUC | **0.977** (95% CI 0.966–0.986) |
| PR-AUC (average precision) | 0.935 (0.908–0.960) |
| Accuracy / sensitivity / specificity at score 0.5 | 92.6% / 76.4% / 97.6% |
| Cancers flagged RED / sent to RED or AMBER / called GREEN | 78.4% / **97.3%** / **2.7%** |
| Non-cancers called GREEN / flagged RED | 79.8% / **2.4%** |
| Precision of RED / negative predictive value of GREEN | 90.6% / 99.0% |
| Photos returned as AMBER | 18.0% |
| Cross-validated ROC-AUC (2,580 development photos, out-of-fold) | 0.953 |

| True class | RED | AMBER | GREEN |
|---|---|---|---|
| cancer (148) | **116 (78.4%)** | 28 (18.9%) | **4 (2.7%)** |
| non-cancer (490) | **12 (2.4%)** | 87 (17.8%) | **391 (79.8%)** |

![Triage outcome on the test photos](reports/figures/eval_triage_matrix.png)

**Why is the test AUC (0.977) higher than the cross-validated AUC (0.953)?** Each test prediction averages all five
fold models, while each out-of-fold prediction comes from one; and the test split turned out somewhat easier than an
average fold. A nearest-neighbour check found no extra similarity between test and development photos (no leakage).
Treat **~0.95** as the realistic in-distribution figure and expect lower on photos from a new clinic, camera or
population.

---

## 3. Datasets

Six image sources were combined. The first three are the two Kaggle datasets of the project brief (zaidpy ships two
versions, treated as separate sources); the other three are clinical photo collections with clinician diagnoses that
were added because the brief datasets turned out to be small, heavily duplicated and partly mislabelled.

| Source (short name) | Where | Kind | Original categories → label used | Raw files |
|---|---|---|---|---|
| `zaidpy_v1` | [Kaggle zaidpy/oral-cancer-dataset](https://www.kaggle.com/datasets/zaidpy/oral-cancer-dataset) ("Oral Cancer Dataset") | web-collected | cancer (500) → cancer · non cancer (250) → non-cancer | 750 |
| `zaidpy_v2` | same Kaggle page ("Oral cancer Dataset 2.0") | web-collected | cancer (500) → cancer · non cancer (450) → non-cancer | 950 |
| `shivam` | [Kaggle shivam17299/oral-cancer-lips-and-tongue-images](https://www.kaggle.com/datasets/shivam17299/oral-cancer-lips-and-tongue-images) | web-collected lips / tongue | cancer (87) → cancer · non-cancer (44) → non-cancer | 131 |
| `chandrashekar` | Chandrashekar et al., Oral Images Dataset, [Mendeley mhjyrn35p4 v2](https://data.mendeley.com/datasets/mhjyrn35p4/2) ([Kaggle mirror](https://www.kaggle.com/datasets/mohamedgobara/oral-lesions-malignancy-detection-dataset)) | clinical, India (mobile / intra-oral camera); original photos only, not the augmented copies | malignant_lesions (158) → cancer · benign_lesions (165) → non-cancer | 323 |
| `photomoci` | [PhotoMOCI, Kaggle marcoparola7](https://www.kaggle.com/datasets/marcoparola7/poci-photographic-oral-cancer-imaging-dataset) (Universities of Pisa & Palermo) | clinical photographs, Italy | neoplastic (219) → cancer · aphthous (193) + traumatic (257) → non-cancer | 669 |
| `srilanka` | [Oral cavity images, Kaggle nazzmullxdxd](https://www.kaggle.com/datasets/nazzmullxdxd/oral-cavity-images-for-oral-cancer) (Piyarathne et al., *Oral Oncology* 2024) | clinical mobile-phone photos, Sri Lanka, with patient ids | oral cancer (129) → cancer · benign (736) + healthy (727) → non-cancer · OPMD (1,407) → kept out | 2,999 |
| **Total** | | | 1,593 cancer · 2,822 non-cancer · 1,407 OPMD | **5,822** |

*Oral potentially malignant disorders* (OPMD: oral submucous fibrosis, lichen planus, leukoplakia, erythroplakia …)
are **not** forced into either class; they are scored separately as an exploratory analysis (section 6.9).

**Cleaning funnel:** 5,822 raw files → 1 truncated file excluded → **4,628 unique photographs** after removing
copies → 1,406 OPMD photographs set aside and 4 photographs with contradictory labels removed → **3,218 unique,
label-consistent photographs** (766 cancer, 2,452 non-cancer) for the cancer / non-cancer task.

**Final split** (no photograph, copy or patient is shared between test and development, or between folds):

| Source | dev cancer | dev non-cancer | test cancer | test non-cancer | Total |
|---|---|---|---|---|---|
| zaidpy_v1 | 97 | 141 | 26 | 33 | 297 |
| zaidpy_v2 | 74 | 156 | 16 | 40 | 286 |
| shivam | 50 | 33 | 10 | 7 | 100 |
| chandrashekar | 121 | 125 | 29 | 31 | 306 |
| photomoci | 174 | 347 | 40 | 88 | 649 |
| srilanka | 102 | 1,160 | 27 | 291 | 1,580 |
| **Total** | **618** | **1,962** | **148** | **490** | **3,218** |

The 2,580 development photos are divided into 5 cross-validation folds of 495–566 photos (119–129 cancers each).

> **The image data is not part of this repository** (about 10 GB, and the images belong to their publishers).
> Download it from the links above and place it as described in [section 10](#10-reproducing-the-training).
> Running the model does **not** need the datasets.

---

## 4. Exploratory data analysis (EDA)

Full analysis with all tables and figures: [`notebooks/01_EDA_Oral_Cancer.ipynb`](notebooks/01_EDA_Oral_Cancer.ipynb).

### 4.1 Inventory

![Files per source and class](reports/figures/eda_01_inventory.png)

The cancer share differs strongly between sources (after cleaning: 8% of the Sri Lankan photos, 31–49% in zaidpy,
PhotoMOCI and Chandrashekar, 60% in shivam) — a model could score well by recognising the *source* (camera, lighting, framing, watermark) instead of
the lesion. This shaped the training (source-balanced sampling) and the evaluation (per-source metrics).

### 4.2 File-level problems

* **590 files lie about their format** (WEBP / AVIF / PNG / MPO saved as `.jpg`/`.jpeg`): PhotoMOCI 294,
  zaidpy_v1 141, zaidpy_v2 151, shivam 4.
* **2,918 files carry an EXIF rotation flag** and must be rotated on load; **210** are palette/alpha images
  (composited on white); **1** Sri Lankan file is truncated (excluded).
* One robust loader (`src/data_utils.load_rgb`) is used for training **and** inference.

### 4.3 Image geometry

| Source | median width × height (px) | median megapixels |
|---|---|---|
| zaidpy_v1 | 495 × 435 | 0.23 |
| zaidpy_v2 | 486 × 494 | 0.27 |
| shivam | 642 × 464 | 0.31 |
| chandrashekar | 518 × 535 | 0.27 |
| photomoci | 2,816 × 2,816 | 5.95 |
| srilanka | 4,000 × 3,264 | 12.00 |

Resolution ranges from ~90 px web thumbnails to 40+ megapixel clinical photos and is tied to the source, so every
photo is resized to a common size and resolution cannot become a shortcut.

![Image geometry](reports/figures/eda_03_geometry.png)

### 4.4 Duplicates and leakage — the most important finding

* **20.5% of all files are copies** of another file: 5,822 files contain 1,067 byte-identical copies and form only
  4,628 distinct photographs. Inside the brief datasets it is 46%: zaidpy 2.0 re-uses 66.5% of v1's photographs and
  66.3% of shivam's photographs also appear in zaidpy.
* Duplicate links found: perceptual hash 1,693 · MD5 1,067 · SIFT keypoint matching 67 · DINOv2 embedding 18.
* **A naive random 80/20 split of the files would put a copy of a training photo in 38.8% (± 1.7%) of the test
  photos** (68.7% with the brief datasets alone) — reported accuracy would mostly measure memorisation. Every split in
  this project is therefore made on duplicate groups and patient ids.

![Duplicates per source](reports/figures/eda_04_duplicates.png)

### 4.5 Label errors in the brief data

zaidpy re-publishes photos of the Chandrashekar clinical dataset byte-for-byte, and **125 photographs (202 files)
that clinicians labelled *benign lesion* sit in zaidpy's CANCER folder** (130 files in v1, 72 in v2). Rule: when a
clinical source publishes a photo, the clinicians' label is used; **4 photographs (13 files) whose labels still
contradict each other are removed.**

### 4.6 Colour

Global colour statistics separate the classes only weakly — the best single feature is the share of reddish pixels
(AUC 0.634), then CIELAB a* (0.627) and mean red (0.594). The classifier must learn local texture and shape, and
colour augmentation is kept mild (no grayscale augmentation, tiny hue jitter).

![Colour features by class](reports/figures/eda_09_colour.png)

### 4.7 Image quality (basis of the AMBER "poor image" result)

* Typical quality values differ by source: brightness 102–131, contrast 34–57, sharpness 769–2,041 (variance of the
  Laplacian), colourfulness 41–50.
* With the final thresholds (section 5.9) **45 of the 3,218 dataset photos (1.4%) would fail** the gate: 31 low
  resolution, 10 low contrast, 3 blurry, 1 over-exposed.
* On 1,000 development photos degraded synthetically, the gate rejects **1.2% of the clean photos but 98–100% of
  strongly blurred, dark, hazy, grayscale or thumbnail-sized ones** (84% of over-exposed, 57% of mildly blurred).

![Quality metrics](reports/figures/eda_11_quality.png)
![Quality gate check](reports/figures/eda_13_quality_gate_check.png)

### 4.8 Embedding space: learnability and source bias

Frozen, self-supervised DINOv2 ViT-S/14 features (never trained on these labels):

* A linear probe separates cancer from non-cancer with **AUC 0.915** (5-fold CV on dev) — the task is learnable.
* Within-source AUC: zaidpy_v1 0.979 · zaidpy_v2 0.975 · shivam 0.904 · chandrashekar 0.849 · photomoci 0.818 ·
  srilanka 0.871. **The clinical photos are much harder** (benign ulcers vs cancer) than the web images.
* The **source** of a photo can be predicted with **88.5% accuracy** (chance 48.9%) — a shortcut risk, countered
  by source-balanced sampling and per-source evaluation.

![t-SNE of DINOv2 embeddings](reports/figures/eda_15_tsne.png)

### 4.9 "Is this an oral photo?" check

The mean cosine similarity of a photo to its 5 nearest development photos (DINOv2) flags **0.6% of real test
photos** and **all 20** unrelated images (astronaut, cat, text, microscopy, coins …).

![Out-of-distribution similarity](reports/figures/eda_16_ood.png)

### 4.10 Key findings and what they changed

| # | Finding | Consequence for the model |
|---|---|---|
| 1 | Two very different worlds: small web images (~0.25 MP) in the brief sets, 6–12 MP clinical photos in the added sets; 1,407 OPMD photos | common input size; OPMD analysed separately |
| 2 | 20.5% duplicate files; a naive split leaks copies into 38.8% of test photos | splits on duplicate groups + patient ids; zero leakage asserted |
| 3 | 125 clinically benign photos labelled CANCER in zaidpy | clinical labels win; 4 unresolvable photos removed |
| 4 | 590 mislabelled formats, 2,918 EXIF rotations, 1 truncated file | one robust loader for training and inference; unreadable files → AMBER |
| 5 | Resolution and style depend on the source | resizing; crop / lighting / blur augmentation |
| 6 | Colour alone is weak (best AUC 0.63) | CNNs learn texture; mild colour augmentation only |
| 7 | Learnable (probe AUC 0.915) but clinical photos are much harder (0.82–0.87) | per-source reporting; clinical sets are the realistic benchmark |
| 8 | Source is recognisable (88.5%) and cancer share differs by source | source-balanced sampling; per-source evaluation |
| 9 | Quality gate rejects 1.2% of clean but 98–100% of badly degraded photos | bad captures → AMBER "recapture" before scoring |
| 10 | Oral-photo check flags 0.6% of test photos and 20/20 unrelated images | non-oral inputs → AMBER |
| 11 | 3,218 clean photos: 2,580 dev (5 folds) + 638 test | thresholds from out-of-fold predictions; test used once |

---

## 5. How the model is built

Notebook walk-through: [`notebooks/02_Model_Training_and_Evaluation.ipynb`](notebooks/02_Model_Training_and_Evaluation.ipynb).

| Step | Script |
|---|---|
| clean, de-duplicate, split, image cache | `src/prepare_data.py` |
| 5-fold cross-validated fine-tuning | `src/train.py` |
| choice of the ensemble (out-of-fold only) | `src/select_ensemble.py` |
| calibration, thresholds, oral-photo reference | `src/calibrate.py` |
| one-time test evaluation | `src/evaluate.py` |
| ablation (do the extra datasets help?) | `src/ablation.py` |
| inference engine | `src/triage.py`, `predict.py` |

### 5.1 Loading images

`load_rgb` opens any common format regardless of its file extension, applies the EXIF orientation, composites
palette/alpha images on white, converts 16-bit / CMYK / grayscale to RGB, takes the first frame of multi-frame files
and detects truncated files. Large JPEGs are decoded at reduced scale.

### 5.2 Duplicate detection (`src/data_utils.py`)

Files linked by any of these signals form one *duplicate group* (union-find) = one real photograph:

| Signal | Rule | Catches |
|---|---|---|
| MD5 of the file bytes | identical | identical files |
| 64-bit perceptual hash under all 8 rotations / flips | Hamming distance ≤ 8; matches with distance > 2 must also have DINOv2 cosine ≥ 0.85 | re-encoded, resized, rotated, flipped copies |
| DINOv2 ViT-S/14 embedding | cosine ≥ 0.96 | watermarked / colour-edited copies |
| DINOv2 neighbours (15 per photo, cosine ≥ 0.86) checked with SIFT + RANSAC | ≥ 20 geometrically consistent keypoint matches | crops and zooms |

In the two clinical sets with standardized framing (Sri Lanka, PhotoMOCI) different patients' photos look alike, so
there only copy-level evidence counts (identical bytes, or a near-identical hash **and** cosine ≥ 0.95).

### 5.3 Labels

One file represents each photograph (clinical original first, then the largest image). If a clinical source
(Chandrashekar, PhotoMOCI, Sri Lanka) publishes the photo, its label is used; remaining contradictions → photo
removed; OPMD → kept out of the binary task.

### 5.4 Leak-free split (`src/prepare_data.py`)

* **Split groups:** every copy of a photograph, all photos of the same patient / session (ids of every copy count),
  and near-identical photos (DINOv2 cosine ≥ 0.93, except between two photos of a set that has patient ids).
* **Test split (20%):** `StratifiedGroupKFold` (stratified by class × source, grouped by split group, seed 42) gives 5
  candidate folds; the one whose class × source counts are closest to 20% of every stratum (chi-square distance) is
  the test split. This was decided on labels only, before any training.
* **Development split (80%):** divided into 5 cross-validation folds with the same stratification and grouping.
* The code asserts that no duplicate group or split group is shared between test and dev or between folds.
* **Training cache:** every unique photo is stored once with its short side ≤ 448 px (JPEG quality 95).

### 5.5 Training (`src/train.py`)

Recipe shared by every model:

| Setting | Value |
|---|---|
| Backbone | ImageNet-pretrained weights from [timm](https://github.com/huggingface/pytorch-image-models) (table below) |
| Head | new linear layer with **1 output** (malignant-like logit), initialised N(0, 0.01), dropout 0.3 before it |
| Stochastic depth | drop-path 0.1 (ResNet-50: 0.05) |
| Loss | binary cross-entropy on the logit with label smoothing 0.05 (targets 0.025 / 0.975) |
| Optimiser | AdamW; weight decay 0.05 (none on norm / bias parameters); the head learns 5× faster (weight decay 1e-4) |
| Learning-rate schedule | 2 epochs linear warm-up, then cosine decay to 1% of the base rate |
| Epochs | fixed schedule, **no early stopping** (so out-of-fold predictions are not optimistically selected) |
| Batch size | 32 (16 at 384 px) |
| Precision | bfloat16 mixed precision, gradient clipping at norm 2.0 |
| Weight averaging | exponential moving average of the weights (decay 0.99, with warm-up); **the EMA weights are saved** |
| Training augmentation | RandomResizedCrop (scale 0.5–1.0, ratio 0.75–1.33), horizontal flip, rotation ±25° (p = 0.5), ColorJitter (brightness 0.25, contrast 0.25, saturation 0.15, hue 0.02), Gaussian blur (p = 0.15), RandomErasing (p = 0.2) |
| Evaluation transform | whole image resized to a square (224 or 384 px), ImageNet normalisation, **no centre crop** (lesions can be anywhere) |
| Test-time augmentation | mean logit of the photo and its horizontal mirror |
| Cross-validation | 5 folds; the model for fold *k* trains on the other 4 development folds (seed 42 + *k*) |
| Source-balanced sampling | sampling weight = n(source) / (2 · n(source, label)), capped at 4: within every source cancer and non-cancer are drawn 50/50, so the source carries no information about the label, while each source keeps its share of every epoch |

Architectures:

| Architecture | timm weights | Parameters | Base learning rate |
|---|---|---|---|
| ConvNeXt-Tiny | `convnext_tiny.fb_in22k_ft_in1k` | ≈ 28 M | 1e-4 |
| EfficientNetV2-S | `tf_efficientnetv2_s.in21k_ft_in1k` | ≈ 20 M | 2e-4 |
| ResNet-50 | `resnet50.a1_in1k` | ≈ 24 M | 4e-4 |
| Swin-Tiny | `swin_tiny_patch4_window7_224.ms_in22k_ft_in1k` | ≈ 28 M | 1e-4 |
| EfficientNet-B0 | `efficientnet_b0.ra_in1k` | ≈ 4 M | 4e-4 |

### 5.6 All trained models (11 × 5 folds)

AUCs are **out-of-fold** on the development split of the dataset each model was trained on (no test photo involved).

| Model folder | Architecture | Size | Epochs | Training data | Sampling | OOF AUC | Mean fold AUC (sd) | OOF accuracy | Minutes | Role |
|---|---|---|---|---|---|---|---|---|---|---|
| `convnext_tiny_full224e10` | ConvNeXt-Tiny | 224 | 10 | all sources | source-balanced | 0.944 | 0.945 (0.009) | 90.0% | 16 | **final ensemble** |
| `convnext_tiny_full384` | ConvNeXt-Tiny | 384 | 10 | all sources | source-balanced | 0.943 | 0.943 (0.014) | 90.7% | 41 | **final ensemble** |
| `effnetv2_s_full224` | EfficientNetV2-S | 224 | 10 | all sources | source-balanced | 0.933 | 0.933 (0.009) | 91.2% | 19 | **final ensemble** |
| `convnext_tiny_full224` | ConvNeXt-Tiny | 224 | 15 | all sources | source-balanced | 0.940 | 0.942 (0.013) | 90.8% | 22 | candidate; ablation "all data" model |
| `resnet50_full224` | ResNet-50 | 224 | 10 | all sources | source-balanced | 0.924 | 0.925 (0.010) | 88.9% | 16 | candidate |
| `convnext_tiny_brief224` | ConvNeXt-Tiny | 224 | 15 | brief datasets only | source-balanced | 0.968 | 0.969 (0.006) | 91.8% | 10 | ablation "brief only" model |
| `convnext_tiny_orig224` | ConvNeXt-Tiny | 224 | 20 | brief datasets, published labels | none | 0.973 | 0.974 (0.006) | 92.0% | 15 | architecture screening |
| `effnetv2_s_orig224` | EfficientNetV2-S | 224 | 20 | brief datasets, published labels | none | 0.972 | 0.973 (0.010) | 92.1% | 16 | architecture screening |
| `resnet50_orig224` | ResNet-50 | 224 | 20 | brief datasets, published labels | none | 0.971 | 0.973 (0.010) | 90.5% | 17 | architecture screening |
| `swin_tiny_orig224` | Swin-Tiny | 224 | 20 | brief datasets, published labels | none | 0.968 | 0.968 (0.013) | 92.9% | 24 | architecture screening |
| `effnet_b0_orig224` | EfficientNet-B0 | 224 | 20 | brief datasets, published labels | none | 0.960 | 0.961 (0.012) | 89.9% | 15 | architecture screening |

How to read it:

* **Architecture screening** (`*_orig224`): five backbones, identical recipe, trained only on the two brief datasets
  with their published labels. ConvNeXt-Tiny, EfficientNetV2-S and ResNet-50 came out on top (0.971–0.973), ahead of
  Swin-Tiny (0.968) and EfficientNet-B0 (0.960), so those three went forward.
* **Full models** (`*_full*`): the cleaned multi-source dataset. Their AUCs are lower than the screening's because
  the clinical photos are much harder (section 4.8) — not because the models are worse.
* Screening and ablation AUCs come from different, easier development sets and are **not** comparable with the full
  models.
* Learning curves of every fold are in notebook 02, section 1.

### 5.7 Choosing the ensemble (`src/select_ensemble.py`)

Every combination of the five full-data models is scored on the **out-of-fold** predictions only (equal-weight mean
of logits). Rule, fixed before the last model finished training: take the highest OOF AUC, but every additional model
must add at least 0.001 AUC (averaging more models adds inference time, not overfitting risk, so the tolerance only
drops members that contribute nothing). The test split plays no part. Full table:
[`reports/ensemble_selection.csv`](reports/ensemble_selection.csv).

| Ensemble | Models | OOF AUC | Specificity at 95% sensitivity | Sensitivity at 95% specificity | AMBER share | Mean within-source AUC |
|---|---|---|---|---|---|---|
| all five full models | 5 | 0.9537 | 77.2% | 78.0% | 17.7% | 0.946 |
| without `convnext_tiny_full224` | 4 | 0.9535 | 75.5% | 77.8% | 19.0% | 0.947 |
| **ConvNeXt 224 (10 ep) + ConvNeXt 384 + EfficientNetV2-S** | **3** | **0.9534** | **77.0%** | **78.3%** | **17.8%** | **0.943** |
| without `resnet50_full224` | 4 | 0.9530 | 77.3% | 78.8% | 17.4% | 0.942 |
| best single model (`convnext_tiny_full224e10`) | 1 | 0.9444 | 67.6% | 75.1% | 25.7% | 0.938 |

The three-model ensemble is within 0.001 of the best AUC with the fewest models → **final model = 3 architectures ×
5 folds = 15 networks**. Its out-of-fold AUC per source: zaidpy_v1 0.974 · zaidpy_v2 0.991 · shivam 0.910 ·
chandrashekar 0.904 · photomoci 0.964 · srilanka 0.917.

### 5.8 Calibration and the RED / AMBER / GREEN cut-offs (`src/calibrate.py`)

* **Platt calibration** on the out-of-fold ensemble logits: `p = sigmoid(0.838 × logit − 0.074)`.
* **t_green = 0.0522**: the highest score such that at least 95% of out-of-fold cancers score above it (≤ 5% of
  cancers can be GREEN). Missing a cancer is the costly error of a screening tool.
* **t_red = 0.4178**: the lowest score such that at least 95% of out-of-fold non-cancers score below it (≤ 5% of
  non-cancers are flagged RED).
* Everything in between is AMBER ("uncertain output → expert review").
* On the 2,580 out-of-fold predictions this gives: cancers RED 78.3% / GREEN 4.9%; non-cancers GREEN 77.0% / RED
  5.0%; AMBER 17.8%.

![Calibration](reports/figures/eval_calibration.png)

### 5.9 Image-quality gate (`src/quality.py`)

Measured on a working copy whose long side is at most 512 px. Any failed check → AMBER `poor_image_quality` with a
plain-language reason.

| Check | Metric | AMBER if |
|---|---|---|
| resolution | shorter side of the photo | < 128 px |
| under-exposed | mean gray level · share of pixels darker than 20 | < 40 · > 60% |
| over-exposed / glare | mean gray level · share of pixels brighter than 245 | > 225 · > 35% |
| washed-out / hazy | standard deviation of gray levels | < 18 |
| blurred | variance of the Laplacian | < 35 |
| no colour | Hasler–Süsstrunk colourfulness | < 8 |

### 5.10 Oral-photo (out-of-distribution) check

DINOv2 ViT-S/14 (`vit_small_patch14_dinov2.lvd142m`, 224 px) embeds the photo; the mean cosine similarity to its 5
nearest neighbours among the 2,580 development photos must be at least **0.6696** (the 1st percentile of the
development photos' own similarity). Otherwise → AMBER `not_an_oral_cavity_image`.

### 5.11 Inference engine (`src/triage.py`)

`OralCancerTriage` loads `models/triage_config.json`, the 15 fold networks, the DINOv2 model and the reference
embeddings once. For each photo: decode with `load_rgb` (≤ 1024 px long side) → quality gate → oral-photo check →
15 networks × (photo + mirror) → mean logit → Platt calibration → cut-offs → result dictionary. `save_gradcam`
produces a Grad-CAM heat-map from the first ConvNeXt fold model.

---

## 6. Evaluation — all metrics

All numbers in this section come from [`reports/test_metrics.json`](reports/test_metrics.json) (test split, 638
photos, 148 cancers = 23.2% prevalence) unless marked *out-of-fold*. 95% confidence intervals: stratified bootstrap,
2,000 resamples.

### 6.1 Threshold-free metrics

| Metric | Value | 95% CI |
|---|---|---|
| ROC-AUC | 0.977 | 0.966–0.986 |
| PR-AUC (average precision) | 0.935 | 0.908–0.960 |
| Brier score | 0.053 | |
| Expected calibration error (10 bins) | 0.034 | |

![ROC and precision-recall curves](reports/figures/eval_roc_pr.png)

### 6.2 Metrics at each operating point

Calibrated score only (before the quality gate / oral-photo check).

| Metric | score ≥ 0.5 | RED cut-off (≥ 0.4178) | not-GREEN cut-off (≥ 0.0522) |
|---|---|---|---|
| Accuracy | 92.6% | 93.1% | 85.4% |
| Sensitivity (recall) | 76.4% (69.6–83.1) | 79.7% (73.0–86.5) | 97.3% (94.6–99.3) |
| Specificity | 97.6% (96.1–98.8) | 97.1% (95.5–98.6) | 81.8% (78.4–85.3) |
| Precision (PPV) | 90.4% | 89.4% | 61.8% |
| Negative predictive value | 93.2% | 94.1% | 99.0% |
| F1 score | 0.828 | 0.843 | 0.756 |
| Balanced accuracy | 87.0% | 88.4% | 89.6% |
| Matthews correlation (MCC) | 0.786 | 0.801 | 0.694 |
| True positives / false negatives | 113 / 35 | 118 / 30 | 144 / 4 |
| False positives / true negatives | 12 / 478 | 14 / 476 | 89 / 401 |

### 6.3 Confusion matrices

| score ≥ 0.5 | predicted cancer | predicted non-cancer |
|---|---|---|
| **cancer** | 113 | 35 |
| **non-cancer** | 12 | 478 |

| RED cut-off | predicted cancer | predicted non-cancer |
|---|---|---|
| **cancer** | 118 | 30 |
| **non-cancer** | 14 | 476 |

| not-GREEN cut-off | predicted cancer | predicted non-cancer |
|---|---|---|
| **cancer** | 144 | 4 |
| **non-cancer** | 89 | 401 |

### 6.4 Triage outcome (complete pipeline)

| | All 638 test photos | 622 photos accepted by the gates |
|---|---|---|
| Cancers flagged RED | 78.4% | 79.5% |
| Cancers sent to RED or AMBER (not cleared) | **97.3%** | 97.3% |
| Cancers called GREEN | **2.7%** (4) | 2.7% |
| Non-cancers called GREEN | 79.8% | 82.1% |
| Non-cancers flagged RED | **2.4%** (12) | 2.5% |
| Precision of RED | 90.6% | 90.6% |
| Negative predictive value of GREEN | 99.0% | 99.0% |
| AMBER — all | 18.0% | 15.9% |
| AMBER — uncertain score | 15.5% | 15.9% |
| AMBER — poor image | 1.9% | — |
| AMBER — not an oral photo | 0.6% | — |

The 4 cancers called GREEN all scored just below the GREEN cut-off. At this test set's 23% cancer share RED is right
90.6% of the time; in a real screening population, where cancer is rare, a RED flag would be a false alarm far more
often.

![Score distribution and zones](reports/figures/eval_score_zones.png)

### 6.5 Per source (test split)

Metrics at score 0.5:

| Source | Photos | Cancers | ROC-AUC (95% CI) | Accuracy | Sensitivity | Specificity | Precision | NPV | F1 | MCC |
|---|---|---|---|---|---|---|---|---|---|---|
| zaidpy_v1 | 59 | 26 | 0.997 (0.984–1.000) | 89.8% | 76.9% | 100.0% | 100.0% | 84.6% | 0.870 | 0.807 |
| zaidpy_v2 | 56 | 16 | 0.984 (0.953–1.000) | 92.9% | 75.0% | 100.0% | 100.0% | 90.9% | 0.857 | 0.826 |
| shivam | 17 | 10 | 0.900 (0.714–1.000) | 70.6% | 70.0% | 71.4% | 77.8% | 62.5% | 0.737 | 0.408 |
| chandrashekar | 60 | 29 | 0.961 (0.902–0.997) | 86.7% | 75.9% | 96.8% | 95.7% | 81.1% | 0.846 | 0.747 |
| photomoci | 128 | 40 | 0.996 (0.989–1.000) | 96.9% | 100.0% | 95.5% | 90.9% | 100.0% | 0.952 | 0.932 |
| srilanka | 318 | 27 | 0.961 (0.934–0.981) | 93.7% | 44.4% | 98.3% | 70.6% | 95.0% | 0.545 | 0.529 |

Triage per source:

| Source | Cancers RED | Cancers GREEN | Non-cancers GREEN | Non-cancers RED | AMBER | Precision of RED | NPV of GREEN |
|---|---|---|---|---|---|---|---|
| zaidpy_v1 | 80.8% | 0.0% | 69.7% | 0.0% | 25.4% | 100% | 100% |
| zaidpy_v2 | 75.0% | 0.0% | 85.0% | 0.0% | 17.9% | 100% | 100% |
| shivam | 70.0% | 10.0% | 71.4% | 14.3% | 17.6% | 87.5% | 83.3% |
| chandrashekar | 79.3% | 3.4% | 80.6% | 3.2% | 16.7% | 95.8% | 96.2% |
| photomoci | 97.5% | 0.0% | 61.4% | 4.5% | 24.2% | 90.7% | 100% |
| srilanka | 51.9% | 7.4% | 85.9% | 2.1% | 14.5% | 70.0% | 99.2% |

Sri Lankan cancers (phone photos from screening clinics, closest to the intended use) score lower than the others
(median 0.44), so a much larger share of them lands in AMBER instead of RED (14 RED, 11 AMBER, 2 GREEN of 27,
against 102 RED, 17 AMBER, 2 GREEN of the 121 cancers from the other sources). shivam has only 17 test
photos, so its figures are very uncertain.

![Per-source AUC](reports/figures/eval_per_source_auc.png)

### 6.6 Per original category (test split)

| Category (source) | True class | RED | AMBER | GREEN |
|---|---|---|---|---|
| cancer (zaidpy, shivam) | cancer | 40 | 11 | 1 |
| neoplastic (PhotoMOCI) | cancer | 39 | 1 | 0 |
| malignant_lesions (Chandrashekar) | cancer | 23 | 5 | 1 |
| oral cancer (Sri Lanka) | cancer | 14 | 11 | 2 |
| non cancer (zaidpy) | non-cancer | 0 | 16 | 57 |
| non-cancer (shivam) | non-cancer | 1 | 1 | 5 |
| benign_lesions (Chandrashekar) | non-cancer | 1 | 5 | 25 |
| aphthous ulcer (PhotoMOCI) | non-cancer | 1 | 11 | 28 |
| traumatic ulcer (PhotoMOCI) | non-cancer | 3 | 19 | 26 |
| benign (Sri Lanka) | non-cancer | 4 | 22 | 109 |
| healthy (Sri Lanka) | non-cancer | 2 | 13 | 141 |

Benign ulcers (aphthous, traumatic) are the hardest negatives: they are the most frequent non-cancers in AMBER.

### 6.7 Robustness to bad photos and non-oral images

250 test photos per degradation; share returned as AMBER and share of degraded **cancer** photos called GREEN:

| Degradation | How | AMBER | Cancer photos called GREEN |
|---|---|---|---|
| strong blur | Gaussian blur, radius = 1% of the long side | 98.4% | 0.0% |
| under-exposed | brightness × 0.2 | 100.0% | 0.0% |
| over-exposed | brightness × 2.8 | 91.6% | 0.0% |
| haze / low contrast | contrast × 0.2 | 100.0% | 0.0% |
| grayscale | colour removed | 100.0% | 0.0% |
| tiny thumbnail | short side 100 px | 100.0% | 0.0% |

**Non-oral images** (20 scikit-image sample pictures, random noise, a flat skin-tone image): **22 of 22 → AMBER**.

![Robustness](reports/figures/eval_robustness.png)

### 6.8 Ablation — did the extra datasets help?

Same architecture and recipe (ConvNeXt-Tiny, 224 px, 15 epochs), trained on all data (`convnext_tiny_full224`) vs only
on the photos of the two brief datasets (`convnext_tiny_brief224`), both scored on the same test photos (paired
stratified bootstrap of the AUC difference; [`reports/ablation.json`](reports/ablation.json)):

| Test photos | n (cancers) | AUC, all data | AUC, brief datasets only | Difference (95% CI) | P(difference ≤ 0) |
|---|---|---|---|---|---|
| all | 638 (148) | **0.967** | 0.899 | **+0.068** (+0.047 to +0.092) | < 0.001 |
| from the brief datasets | 189 (80) | 0.972 | 0.980 | −0.007 (−0.027 to +0.010) | 0.80 — not significant |
| only in the clinical sources | 449 (68) | **0.962** | 0.874 | **+0.088** (+0.052 to +0.127) | < 0.001 |

A model trained on the brief datasets alone looks excellent on web photos but fails to transfer to clinical photos;
the added clinical data fixes this at no measurable cost.

### 6.9 Oral potentially malignant disorders (exploratory, never used for training)

1,406 Sri Lankan OPMD photos: **RED 6.0%, AMBER 20.6%, GREEN 73.4%**, median score 0.036 (Sri Lankan test medians:
healthy 0.033, benign 0.036, oral cancer 0.444). The score rises with the known risk of malignant change —
erythroplakia median 0.28 (45% RED), leukoplakia 0.07 (22% RED), lichen planus 0.04, submucous fibrosis 0.03 — but
**most of these lesions are GREEN**. The model separates cancer from non-cancer; it is **not** an OPMD detector. This
is exactly why GREEN "does not mean healthy or cancer-free".

### 6.10 Cross-validation (out-of-fold) summary of the final model

| Metric (2,580 development photos, 618 cancers) | Value |
|---|---|
| Out-of-fold ROC-AUC of the 3-model ensemble | 0.953 |
| Best single model (ConvNeXt-Tiny 224, 10 epochs) | 0.944 |
| Specificity at 95% sensitivity / sensitivity at 95% specificity | 77.0% / 78.3% |
| Cancers RED / GREEN | 78.3% / 4.9% |
| Non-cancers GREEN / RED | 77.0% / 5.0% |
| AMBER share | 17.8% |

### 6.11 Where the model looks (Grad-CAM)

Grad-CAM of the first ConvNeXt fold model mostly highlights the lesion itself, not watermarks, arrows, gloves or
instruments; in some photos teeth or the mouth opening also contribute — one more reason a RED flag needs a clinical
examination. Examples are in notebook 02, section 5 (`predict.py --cam` saves maps to `reports/gradcam/`).

---

## 7. Metric definitions

TP / FN / FP / TN = cancers flagged / cancers missed / non-cancers flagged / non-cancers cleared at a given cut-off.

| Metric | Definition |
|---|---|
| Sensitivity (recall) | TP / (TP + FN) — share of cancers flagged |
| Specificity | TN / (TN + FP) — share of non-cancers cleared |
| Precision (PPV) | TP / (TP + FP) — share of flagged photos that are cancer |
| Negative predictive value | TN / (TN + FN) — share of cleared photos that are non-cancer |
| Accuracy | (TP + TN) / all photos |
| Balanced accuracy | (sensitivity + specificity) / 2 |
| F1 score | 2 × precision × recall / (precision + recall) |
| MCC | Matthews correlation coefficient: (TP·TN − FP·FN) / √((TP+FP)(TP+FN)(TN+FP)(TN+FN)), from −1 to 1 |
| ROC-AUC | probability that a random cancer photo scores higher than a random non-cancer photo (threshold-free) |
| PR-AUC | average precision over all cut-offs; depends on the cancer share (23.2% here) |
| Brier score | mean of (score − true label)²; lower is better |
| Expected calibration error | mean gap between predicted score and observed cancer rate over 10 score bins, weighted by bin size |
| Out-of-fold (OOF) | prediction for a development photo by the fold model that did not train on it |

---

## 8. Repository layout and model files

```
README.md                        this file
BACKEND_INTEGRATION.md           how to run the model inside an application backend
predict.py                       command-line triage of photos
requirements.txt                 full environment (training, notebooks, evaluation)
requirements-inference.txt       minimal packages to run the model
notebooks/
  01_EDA_Oral_Cancer.ipynb                exploratory data analysis (executed, with all outputs)
  02_Model_Training_and_Evaluation.ipynb  model comparison, calibration, test results, errors, Grad-CAM, ablation
src/
  config.py           paths, data sources, label mapping, indicator texts, disclaimer
  data_utils.py       robust image loading, de-duplication (hashes, embeddings, SIFT)
  srilanka.py         metadata parser for the Sri Lankan dataset
  quality.py          image-quality metrics and the AMBER quality gate
  embeddings.py       DINOv2 embeddings (duplicates, oral-photo check)
  prepare_data.py     scan → de-duplicate → resolve labels → leak-free split → image cache
  train.py            5-fold cross-validated fine-tuning (timm backbones)
  select_ensemble.py  choice of the final ensemble from out-of-fold predictions only
  calibrate.py        Platt calibration, RED / AMBER / GREEN cut-offs, oral-photo reference
  triage.py           the inference engine (OralCancerTriage)
  evaluate.py         one-time evaluation on the held-out test split → reports/
  ablation.py         effect of the added datasets
models/                          trained weights (Git LFS) + configuration
reports/
  RESULTS.md, test_metrics.json, ablation.json, ensemble_selection.csv
  test_predictions.csv, opmd_predictions.csv, ood_predictions.csv
  figures/            EDA (eda_*.png) and evaluation (eval_*.png) figures
  gradcam/            example Grad-CAM output
logs/                            training and evaluation logs, training queue scripts
```

Not in the repository: `data/` (the datasets, see section 3) and the local Python environment.

### Model files

| Path | Used by the final model | Content |
|---|---|---|
| `models/triage_config.json` | ✅ | ensemble members, calibration, cut-offs, quality thresholds, oral-photo check settings |
| `models/convnext_tiny_full224e10/fold0–4.pt` | ✅ | ConvNeXt-Tiny 224 px, 5 folds (106 MB each) |
| `models/convnext_tiny_full384/fold0–4.pt` | ✅ | ConvNeXt-Tiny 384 px, 5 folds (106 MB each) |
| `models/effnetv2_s_full224/fold0–4.pt` | ✅ | EfficientNetV2-S 224 px, 5 folds (78 MB each) |
| `models/dinov2_vits14_224.pth` | ✅ | DINOv2 ViT-S/14 for the oral-photo check (83 MB) |
| `models/ood_reference_embeddings.npy` | ✅ | DINOv2 embeddings of the 2,580 development photos |
| `models/convnext_tiny_full224/`, `models/resnet50_full224/` | — | candidates not selected for the ensemble |
| `models/convnext_tiny_brief224/` | — | ablation model (brief datasets only) |
| `models/*_orig224/` (5 folders) | — | architecture screening on the brief datasets |

Every model folder also contains `oof.csv` (out-of-fold logits), `test_logits.csv` (per-fold test logits, used only by
the evaluation), `history.json` (learning curves and fold metrics) and `train_config.json` (exact settings).
The `.pt` files are PyTorch `state_dict`s of the EMA weights, loaded with `timm.create_model(..., num_classes=1)`
(see `src/train.py → build_model`). Final model: 1.5 GB; all weights: 5.0 GB.

---

## 9. Installation and usage

### 9.1 Get the code and weights

The weights are stored with [Git LFS](https://git-lfs.com/). Install Git LFS once (Git for Windows already includes
it; on Linux e.g. `sudo apt install git-lfs`), then:

```bash
git lfs install
git clone https://github.com/GeekSomesh/Oral-Cancer.git
```

To download only the final model (1.5 GB instead of 5 GB), see
[BACKEND_INTEGRATION.md](BACKEND_INTEGRATION.md#2-get-the-model-files).

### 9.2 Python environment

Tested with Python 3.11, PyTorch 2.12 (CUDA 13.2) on Windows 11 with an NVIDIA RTX 3050 (6 GB).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux / macOS: source .venv/bin/activate
# 1) install PyTorch for your CUDA version (or CPU) from https://pytorch.org/get-started/locally/
# 2) then either the minimal set to run the model ...
pip install -r requirements-inference.txt
# ... or everything (training, notebooks, evaluation)
pip install -r requirements.txt
```

### 9.3 Command line

```bash
python predict.py path/to/photo.jpg
python predict.py path/to/folder --json results.json   # several photos, results saved as JSON
python predict.py photo.jpg --cam                      # also save a Grad-CAM heat-map to reports/gradcam/
python predict.py photo.jpg --cpu                      # force CPU
```

### 9.4 Python

```python
import sys
sys.path.insert(0, "src")
from triage import OralCancerTriage

engine = OralCancerTriage()               # load once (15 networks + checks)
result = engine.predict("photo.jpg")      # a file path, raw bytes wrapped in io.BytesIO, or a PIL image
print(result["indicator"], "-", result["research_meaning"], "->", result["required_response"])
```

### 9.5 Speed and memory (measured)

| Hardware | Load time | Per photo | Memory |
|---|---|---|---|
| NVIDIA RTX 3050 laptop GPU (6 GB) | 15–30 s | 0.8–1.1 s | 1.6 GB GPU memory |
| Laptop CPU only (10 threads) | ~6 s (files cached) | ~3.7 s | 2.6 GB RAM |

---

## 10. Reproducing the training

1. **Download the datasets** (section 3) into `data/raw/` with these roots (see `src/config.py`):

   ```
   data/raw/zaidpy_oral_cancer/Oral Cancer/Oral Cancer Dataset/          zaidpy v1 (one folder per class)
   data/raw/zaidpy_oral_cancer/Oral cancer Dataset 2.0/OC Dataset kaggle new/   zaidpy v2
   data/raw/shivam_lips_tongue/OralCancer/                               shivam
   data/raw/chandrashekar_oral_lesions/Oral Images Dataset/original_data/   Chandrashekar (originals)
   data/raw/photomoci/                                                   PhotoMOCI (COCO json + images)
   data/raw/srilanka_oral_cavity/                                        Sri Lanka (images + metadata)
   ```

2. **Run the pipeline** from the project root (Windows PowerShell shown; GPU required for training):

   ```powershell
   python -I src\prepare_data.py                     # de-duplication, label resolution, leak-free split, cache
   python -I src\prepare_data.py --sources zaidpy_v1 zaidpy_v2 shivam --tag _orig   # brief-only set (screening)
   python -I src\ablation.py make                    # dev subset of the two brief datasets (ablation)

   # architecture screening (brief datasets, published labels)
   foreach ($a in "effnet_b0","convnext_tiny","resnet50","swin_tiny","effnetv2_s") {
     python -I src\train.py --arch $a --epochs 20 --tag orig224 --dataset dataset_orig.csv }

   # full models: 5-fold cross-validation, source-balanced sampling
   $train = "python -I src\train.py --balance source_label"
   Invoke-Expression "$train --arch convnext_tiny --img-size 224 --epochs 15 --tag full224"
   Invoke-Expression "$train --arch convnext_tiny --img-size 224 --epochs 15 --tag brief224 --dataset dataset_ablation_brief.csv"
   Invoke-Expression "$train --arch resnet50      --img-size 224 --epochs 10 --tag full224"
   Invoke-Expression "$train --arch effnetv2_s    --img-size 224 --epochs 10 --tag full224"
   Invoke-Expression "$train --arch convnext_tiny --img-size 224 --epochs 10 --tag full224e10"
   Invoke-Expression "$train --arch convnext_tiny --img-size 384 --epochs 10 --batch-size 16 --tag full384"

   # ensemble choice and cut-offs from out-of-fold (dev) predictions only
   python -I src\select_ensemble.py --models convnext_tiny_full224 convnext_tiny_full224e10 resnet50_full224 effnetv2_s_full224 convnext_tiny_full384
   python -I src\calibrate.py --models convnext_tiny_full224e10 effnetv2_s_full224 convnext_tiny_full384

   # one-time evaluation on the held-out test split, and the ablation report
   python -I src\evaluate.py
   python -I src\ablation.py report --full convnext_tiny_full224 --brief convnext_tiny_brief224
   ```

Training all 11 models took about 3.5 hours (209 minutes) on an RTX 3050 laptop GPU (times per model in
section 5.6).

---

## 11. Limitations

* **Not a diagnostic device.** Labels come from public datasets (web-collected for the two brief datasets,
  clinician-assigned for the clinical sets); there is no biopsy-confirmed, prospectively collected test set.
  Real-world performance will be lower than the test numbers.
* **Dataset shift.** Web images contain watermarks, arrows, circles and textbook framing; the clinical sets differ in
  camera, lighting and population (India, Italy, Sri Lanka). Source-balanced training and per-source evaluation reduce,
  but do not remove, the risk of shortcut learning.
* **OPMD.** Potentially malignant disorders were not part of the task: 73% of such photos were GREEN. A GREEN result
  says nothing about these lesions.
* **Label noise.** zaidpy / shivam labels could only be checked where they overlap with a clinical dataset (125 wrong
  labels found there); more errors may remain.
* **Phone photos from screening clinics** (Sri Lanka) score lower than other sources: 11 of their 27 test cancers
  were AMBER and only 14 RED, a much weaker result than for the other sources.
* **Grad-CAM** maps mostly sit on the lesion, but teeth and the mouth opening sometimes contribute.
* **The cut-offs** were set on development data; a deployment needs re-calibration on photos from the target setting.
* **GREEN never means healthy or cancer-free.**

---

## 12. Dataset credits

The images belong to their publishers; check each page for its licence before reuse.

* Kaggle `zaidpy/oral-cancer-dataset` (v1 and 2.0).
* Kaggle `shivam17299/oral-cancer-lips-and-tongue-images`.
* Chandrashekar et al., *Oral Images Dataset*, Mendeley Data, doi:10.17632/mhjyrn35p4.2.
* PhotoMOCI, Universities of Pisa and Palermo — Kaggle `marcoparola7/poci-photographic-oral-cancer-imaging-dataset`.
* Piyarathne et al., *Oral Oncology* 2024, Sri Lanka — Kaggle `nazzmullxdxd/oral-cavity-images-for-oral-cancer`.
* Pretrained backbones: timm (ImageNet weights); DINOv2 (Meta AI).
