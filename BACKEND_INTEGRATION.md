# Backend integration guide

How to run the oral-cancer triage model inside an application backend: which model to use, which files to deploy,
how to call it, what it returns and what the app must show. Background on how the model was built and evaluated is in
[README.md](README.md).

> The model is a research prototype, not a medical device. The app must show the indicator's required response and
> the disclaimer exactly as returned (section 7).

---

## 1. Which model to integrate

Integrate the **final triage engine** — the class `OralCancerTriage` in [`src/triage.py`](src/triage.py). It is not a
single network file: it combines four parts, all listed in `models/triage_config.json` and loaded automatically.

| Part | Files | Purpose |
|---|---|---|
| Configuration | `models/triage_config.json` | ensemble members, calibration, RED / AMBER / GREEN cut-offs, quality thresholds, oral-photo check settings |
| Image-quality gate | code in `src/quality.py` | too small, dark, over-exposed, hazy, blurred or grayscale photo → AMBER |
| Oral-photo check | `models/dinov2_vits14_224.pth`, `models/ood_reference_embeddings.npy` | photo that does not look like an oral-cavity photo → AMBER |
| Classifier ensemble (15 networks) | `models/convnext_tiny_full224e10/fold0–4.pt`, `models/convnext_tiny_full384/fold0–4.pt`, `models/effnetv2_s_full224/fold0–4.pt` | calibrated malignant-like score → RED / AMBER / GREEN |

**Do not** deploy or call:

* the other 8 folders in `models/` (`convnext_tiny_full224`, `resnet50_full224`, `convnext_tiny_brief224`,
  `*_orig224`) — they are experiments kept for reproducibility;
* a single fold or a single architecture on its own — the calibration and cut-offs are valid only for the mean of all
  15 networks;
* modified cut-offs — they were chosen on cross-validated data (≤ 5% of cancers GREEN, ≤ 5% of non-cancers RED);
  changing them requires re-running `src/calibrate.py`.

Test-set performance of this engine: ROC-AUC 0.977; 2.7% of cancers GREEN, 2.4% of non-cancers RED, 18% AMBER
(README, section 2).

---

## 2. Get the model files

The weights are stored with Git LFS. Install it once (`git lfs install`; included in Git for Windows; Linux:
`sudo apt install git-lfs`).

**Recommended — final model only (≈ 1.5 GB instead of 5 GB):**

```bash
# Linux / macOS
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/GeekSomesh/Oral-Cancer.git
cd Oral-Cancer
git lfs pull --include="models/convnext_tiny_full224e10/*,models/convnext_tiny_full384/*,models/effnetv2_s_full224/*,models/dinov2_vits14_224.pth"
```

```powershell
# Windows PowerShell
$env:GIT_LFS_SKIP_SMUDGE = "1"; git clone https://github.com/GeekSomesh/Oral-Cancer.git; Remove-Item Env:GIT_LFS_SKIP_SMUDGE
cd Oral-Cancer
git lfs pull --include="models/convnext_tiny_full224e10/*,models/convnext_tiny_full384/*,models/effnetv2_s_full224/*,models/dinov2_vits14_224.pth"
```

Everything: `git clone https://github.com/GeekSomesh/Oral-Cancer.git` (downloads all 5 GB of weights).

**Download the weights once and keep them** (bake them into your Docker image or copy them to your own storage).
LFS downloads from this repository count against its owner's monthly GitHub bandwidth, so do not clone it in every
CI build.

**Check that the weights really downloaded:** each `fold*.pt` must be 78–106 MB. A file of about 130 bytes is only
an LFS pointer — run the `git lfs pull` command above.

### Files needed at runtime

```
src/                                   the whole folder (triage.py imports config, data_utils, embeddings, quality, train)
models/triage_config.json
models/convnext_tiny_full224e10/fold0.pt … fold4.pt
models/convnext_tiny_full384/fold0.pt … fold4.pt
models/effnetv2_s_full224/fold0.pt … fold4.pt
models/dinov2_vits14_224.pth
models/ood_reference_embeddings.npy
predict.py                             optional: command-line tool
```

Keep the repository layout (`src/` next to `models/`), or pass another folder with
`OralCancerTriage(models_dir=...)` — that folder must contain all the `models/` files listed above. Nothing is
downloaded at runtime.

---

## 3. Environment

* Python 3.11 (tested). PyTorch 2.12 with CUDA (tested with CUDA 13.2); CPU-only also works.
* Install PyTorch first for your CUDA version from <https://pytorch.org/get-started/locally/>, then:

  ```bash
  pip install -r requirements-inference.txt
  ```

  That is: torch, torchvision, timm, numpy, pandas, scikit-learn, scipy, pillow, opencv-python-headless
  (+ matplotlib, only for Grad-CAM heat-maps).
* Quick test: `python predict.py path/to/photo.jpg` prints the indicator.

---

## 4. How the engine works for each photo

```
uploaded bytes
  └─► decode: any common format (JPG, PNG, WEBP, AVIF, BMP, TIFF), EXIF rotation applied, ≤ 1024 px long side
  └─► 1. image-quality gate ───────────────── fail ─► AMBER  reason "poor_image_quality"        (image_issues say why)
  └─► 2. oral-photo check (DINOv2, 5-NN) ──── fail ─► AMBER  reason "not_an_oral_cavity_image"
  └─► 3. 15 networks × (photo + mirror image) → mean logit
  └─► 4. Platt calibration → malignant_like_score p
          p ≥ 0.4178           ─► RED    reason "high_model_score"
          0.0522 ≤ p < 0.4178  ─► AMBER  reason "uncertain_model_output"
          p < 0.0522           ─► GREEN  reason "low_model_score"
file that cannot be decoded   ─► AMBER  reason "unreadable_image"  (via engine.unreadable_result)
```

The score is computed even when the photo fails a check, but then `score_reliable` is `false` and the indicator is
AMBER.

---

## 5. Integration code

Rules:

1. **Load the engine once per process at startup** (15–30 s), never per request.
2. **Pass the raw uploaded bytes** wrapped in `io.BytesIO` (or a file path). The engine then decodes the photo exactly
   as in training, including the EXIF rotation of phone photos. If you must pass a `PIL.Image`, apply
   `PIL.ImageOps.exif_transpose` first.
3. **Catch decoding errors** and return `engine.unreadable_result(str(error))` → AMBER "retake".
4. **One prediction at a time per engine** (a lock or a single worker). For more throughput run several worker
   processes, each with its own engine (each needs ~1.6 GB GPU memory, or ~2.6 GB RAM on CPU).
5. `predict()` is blocking (~1 s on a GPU): in async frameworks run it in a thread pool.
6. Do one warm-up prediction at startup; the first call is usually slower.

Framework-independent service module:

```python
# oral_triage_service.py
import io
import sys
import threading
from pathlib import Path

REPO = Path("/path/to/Oral-Cancer")              # folder containing src/ and models/
sys.path.insert(0, str(REPO / "src"))
from triage import OralCancerTriage              # noqa: E402

_engine = OralCancerTriage(models_dir=REPO / "models")   # GPU if available, else CPU; device="cpu" forces CPU
_lock = threading.Lock()


def triage_photo(data: bytes) -> dict:
    """Raw uploaded image bytes -> JSON-serialisable result dict (section 6)."""
    with _lock:
        try:
            return _engine.predict(io.BytesIO(data))
        except Exception as e:                   # corrupt or non-image upload
            return _engine.unreadable_result(str(e))
```

Example HTTP endpoint with FastAPI (`pip install fastapi uvicorn python-multipart`):

```python
from fastapi import FastAPI, File, UploadFile
from fastapi.concurrency import run_in_threadpool

from oral_triage_service import triage_photo

app = FastAPI()


@app.post("/v1/oral-triage")
async def oral_triage(photo: UploadFile = File(...)):
    data = await photo.read()
    return await run_in_threadpool(triage_photo, data)
```

**Backend not written in Python** (Node.js, Java, Go, .NET …): run the module above as a small separate Python service
(for example the FastAPI app) and call it over HTTP from the main backend.

---

## 6. Response format

`predict()` returns a JSON-serialisable `dict`:

| Field | Type | Meaning |
|---|---|---|
| `indicator` | `"RED"` \| `"AMBER"` \| `"GREEN"` | the triage result |
| `research_meaning` | string | fixed text per indicator (table in section 7) |
| `required_response` | string | fixed text per indicator — **must be shown** |
| `reason` | string | `high_model_score`, `uncertain_model_output`, `low_model_score`, `poor_image_quality`, `not_an_oral_cavity_image`, `unreadable_image` |
| `guidance` | list of strings | practical next steps for the user |
| `image_issues` | list of strings | why the photo was rejected (empty if accepted) |
| `malignant_like_score` | float 0–1 or `null` | calibrated ensemble score (`null` for unreadable files) |
| `score_reliable` | bool | `false` when the photo failed the quality gate or the oral-photo check |
| `member_score_range` | `[min, max]` or `null` | lowest and highest score of the 15 networks (agreement indicator) |
| `thresholds` | `{"green_below": 0.0522, "red_at_or_above": 0.4178}` | the cut-offs in use |
| `oral_image_similarity` | float or `null` | similarity to training photos (AMBER below 0.6696) |
| `quality` | object or `null` | `width`, `height`, `min_side`, `brightness`, `contrast`, `dark_frac`, `bright_frac`, `sharpness`, `colorfulness`, `saturation`, `red_frac` |
| `disclaimer` | string | fixed disclaimer — **must be shown** |

Real output for a test photo (RED):

```json
{
  "indicator": "RED",
  "research_meaning": "Malignant-like pattern / referral flag",
  "required_response": "Clinical assessment; not a confirmed cancer diagnosis.",
  "reason": "high_model_score",
  "guidance": [
    "Arrange an in-person examination by a dentist, oral-medicine specialist or doctor soon (ideally within 2 weeks).",
    "Only a clinical examination and, if needed, a biopsy can confirm or exclude cancer.",
    "Bring this image and note how long the lesion has been present and any pain, bleeding or numbness."
  ],
  "image_issues": [],
  "malignant_like_score": 0.4593,
  "score_reliable": true,
  "member_score_range": [0.0235, 0.9361],
  "thresholds": {"green_below": 0.0522, "red_at_or_above": 0.4178},
  "oral_image_similarity": 0.7977,
  "quality": {
    "width": 768, "height": 1024, "min_side": 768, "brightness": 71.044, "contrast": 60.643,
    "dark_frac": 0.205, "bright_frac": 0.0, "sharpness": 580.778, "colorfulness": 38.275,
    "saturation": 127.088, "red_frac": 0.505
  },
  "disclaimer": "Research prototype trained on a few thousand public oral photographs (web-collected Kaggle sets and clinical photo collections from India, Italy and Sri Lanka) without prospective clinical validation. It is not a medical device and cannot diagnose or rule out oral cancer. Any persistent ulcer, red/white patch, lump or non-healing sore (> 2 weeks) should be examined by a dentist or doctor."
}
```

The same photo darkened (AMBER, quality gate):

```json
{
  "indicator": "AMBER",
  "required_response": "Recapture or request expert review.",
  "reason": "poor_image_quality",
  "guidance": [
    "Retake the photo: good lighting, steady hands, lesion in focus and filling most of the frame.",
    "If you cannot get a clear photo, ask a dentist or doctor to look at the area directly."
  ],
  "image_issues": [
    "Image too dark / under-exposed. Use good light (daylight or the phone torch) aimed into the mouth.",
    "Very low contrast (washed-out or hazy image). Clean the lens and retake.",
    "Image is blurry / out of focus. Hold the phone steady, tap to focus on the area of concern and retake.",
    "Image looks grayscale / colour information is missing. A normal colour (RGB) photo is required."
  ],
  "malignant_like_score": 0.0928,
  "score_reliable": false,
  "...": "remaining fields as above"
}
```

---

## 7. What the app must show

| Indicator | Research meaning | Required response (show exactly) |
|---|---|---|
| RED | Malignant-like pattern / referral flag | Clinical assessment; not a confirmed cancer diagnosis. |
| AMBER | Poor image or uncertain output | Recapture or request expert review. |
| GREEN | Lower model score on an accepted image | Does not mean healthy or cancer-free. |

* Always show `indicator`, `required_response`, `guidance` and `disclaimer`.
* For AMBER with `image_issues`, show the issues and offer to retake the photo.
* Never word GREEN as "healthy", "no cancer" or "all clear".
* Do not present `malignant_like_score` to end users as a personal cancer probability; it is calibrated for the
  development photo mix (about 24% cancer), not for the general population.
* Photos of the mouth are health data: store and transmit them only with the user's consent and with encryption.

---

## 8. Performance (measured)

| Hardware | Engine load | Per photo | Memory |
|---|---|---|---|
| NVIDIA RTX 3050 laptop GPU (6 GB) | 15–30 s | 0.8–1.1 s (web images and 12 MP phone photos alike) | 1.6 GB GPU memory |
| Laptop CPU only (10 threads) | ~6 s (files cached) | ~3.7 s | 2.6 GB RAM |

A server GPU is faster. Large photos are decoded at reduced size, so 12 MP uploads cost about the same as small ones;
there is no need to resize on the client (resizing below 128 px on the short side gives AMBER).

On a GPU the networks run in bfloat16, on a CPU in float32: scores can differ in the third decimal, which changes the
indicator only for photos right at a cut-off. The cut-offs were set with GPU (bfloat16) predictions.

---

## 9. Versioning and changes

* Identify the model version by the Git commit of this repository (or a hash of `models/triage_config.json`) and log
  it with every result, together with `indicator`, `reason` and `malignant_like_score`.
* Do not edit `models/triage_config.json` by hand. New cut-offs or a new ensemble come from `src/select_ensemble.py`
  and `src/calibrate.py` (README, section 10).
* Keep the quality gate and the oral-photo check; without them bad or non-oral photos receive meaningless scores.

---

## 10. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `torch.load` fails with `invalid load key, 'v'` or a zip / archive error | the `.pt` / `.pth` file is a Git LFS pointer — run `git lfs pull` (section 2) |
| `ModuleNotFoundError: triage` / `config` | add the repository's `src/` folder to `sys.path` |
| `CUDA out of memory` | ~1.6 GB of free GPU memory is needed; or create the engine with `device="cpu"` |
| first request slow | normal (GPU initialisation); do a warm-up prediction at startup |
| phone photos look rotated in results / unexpected AMBER | pass the original bytes (not a pre-opened image) so EXIF rotation is applied; do not shrink photos below 128 px |
| every photo AMBER `not_an_oral_cavity_image` | wrong or missing `models/ood_reference_embeddings.npy` / `models/dinov2_vits14_224.pth` |
