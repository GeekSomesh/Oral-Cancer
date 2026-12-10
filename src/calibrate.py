"""Turn trained fold models into a calibrated RED / AMBER / GREEN triage configuration.

Everything here is fitted on *out-of-fold* (OOF) predictions of the dev split only; the
held-out test split is never touched (it is used once, in evaluate.py).

Steps
 1. Ensemble: average the OOF logits of the selected architectures.
 2. Calibration: Platt scaling  p = sigmoid(a * logit + b)  fitted on OOF logits.
 3. Operating points on calibrated OOF probabilities:
      GREEN  if p <  t_green  (t_green chosen so that >= target_sensitivity of cancers score above it)
      RED    if p >= t_red    (t_red chosen so that >= target_specificity of non-cancers score below it)
      AMBER  otherwise        ("uncertain output -> expert review")
 4. Out-of-distribution check: an image whose DINOv2 embedding is far from every dev image
    (mean cosine similarity to its 5 nearest dev images below the 1st percentile seen for
    real dev images) is AMBER ("image does not look like an oral-cavity photo -> recapture").
 5. Image-quality gate thresholds (see quality.py / EDA notebook).

Example:  .venv\\Scripts\\python -I src\\calibrate.py --models convnext_tiny effnet_b0
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from config import CACHE_DIR, DATA_PROCESSED, MODELS_DIR, TRIAGE
from quality import QualityThresholds

OOD_K = 5


def load_oof(models: list[str]) -> pd.DataFrame:
    merged = None
    for m in models:
        o = pd.read_csv(MODELS_DIR / m / "oof.csv")[["uid", "fold", "label", "logit"]].rename(columns={"logit": f"logit_{m}"})
        merged = o if merged is None else merged.merge(o, on=["uid", "fold", "label"])
    merged["logit"] = merged[[f"logit_{m}" for m in models]].mean(axis=1)
    return merged


def fit_platt(logit: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    lr = LogisticRegression(C=1e4, max_iter=1000)
    lr.fit(logit.reshape(-1, 1), y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def choose_thresholds(p: np.ndarray, y: np.ndarray, target_sens: float, target_spec: float):
    pos, neg = np.sort(p[y == 1]), np.sort(p[y == 0])
    # t_green: largest t with  mean(pos >= t) >= target_sens  -> the (1-target_sens) quantile of positives
    k = int(np.floor((1 - target_sens) * len(pos)))
    t_green = float(pos[k]) if k < len(pos) else float(pos[-1])
    # t_red: smallest t with  mean(neg < t) >= target_spec   -> just above the target_spec quantile of negatives
    j = int(np.ceil(target_spec * len(neg))) - 1
    t_red = float(np.nextafter(neg[min(max(j, 0), len(neg) - 1)], 1.0))
    if t_red < t_green:  # classes separate very well: keep a minimal uncertainty band around the midpoint
        mid = (t_red + t_green) / 2
        t_green, t_red = mid, mid
    return t_green, t_red


def triage_counts(p, y, t_green, t_red):
    lab = np.where(p >= t_red, "RED", np.where(p < t_green, "GREEN", "AMBER"))
    tab = pd.crosstab(pd.Series(np.where(y == 1, "cancer", "non_cancer"), name="truth"), pd.Series(lab, name="indicator"))
    return lab, tab


def ood_reference(ds: pd.DataFrame, tag: str = ""):
    """Dev-set DINOv2 embeddings + leave-group-out kNN similarity distribution."""
    emb_all = np.load(CACHE_DIR / f"dinov2_files{tag}.npy")
    dev = ds[ds.split == "dev"].reset_index(drop=True)
    ref = emb_all[dev.file_row.values]
    sim = ref @ ref.T
    same = dev.split_group.values[:, None] == dev.split_group.values[None, :]
    sim[same] = -1  # exclude itself and its near-identical siblings
    knn = np.sort(sim, axis=1)[:, -OOD_K:].mean(axis=1)
    return ref, knn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="model folder names under models/")
    ap.add_argument("--target-sensitivity", type=float, default=0.95)
    ap.add_argument("--target-specificity", type=float, default=0.95)
    ap.add_argument("--ood-percentile", type=float, default=1.0)
    ap.add_argument("--tag", default="", help="dataset tag, e.g. _orig (default: main dataset)")
    args = ap.parse_args()

    ds = pd.read_csv(DATA_PROCESSED / f"dataset{args.tag}.csv")
    oof = load_oof(args.models)
    y, logit = oof.label.values, oof.logit.values
    a, b = fit_platt(logit, y)
    p = sigmoid(a * logit + b)
    t_green, t_red = choose_thresholds(p, y, args.target_sensitivity, args.target_specificity)
    lab, tab = triage_counts(p, y, t_green, t_red)

    ref, knn = ood_reference(ds, args.tag)
    ood_th = float(np.percentile(knn, args.ood_percentile))
    np.save(MODELS_DIR / "ood_reference_embeddings.npy", ref.astype(np.float16))

    train_cfgs = {m: json.loads((MODELS_DIR / m / "train_config.json").read_text()) for m in args.models}
    cfg = dict(
        models=[dict(name=m, arch=c["arch"], timm_id=c["timm_id"], img_size=c["img_size"],
                     folds=[int(f) for f in c["folds"].split(",")]) for m, c in train_cfgs.items()],
        tta_hflip=True,
        calibration=dict(method="platt", a=a, b=b),
        thresholds=dict(t_green=t_green, t_red=t_red,
                        target_sensitivity=args.target_sensitivity, target_specificity=args.target_specificity),
        ood=dict(method="dinov2_knn_cosine", k=OOD_K, min_mean_similarity=ood_th,
                 reference="ood_reference_embeddings.npy", percentile=args.ood_percentile),
        quality=QualityThresholds().to_dict(),
        triage=TRIAGE,
        oof_summary=dict(
            n=int(len(y)), auc=float(roc_auc_score(y, p)),
            red_given_cancer=float(np.mean(lab[y == 1] == "RED")),
            green_given_cancer=float(np.mean(lab[y == 1] == "GREEN")),
            red_given_noncancer=float(np.mean(lab[y == 0] == "RED")),
            green_given_noncancer=float(np.mean(lab[y == 0] == "GREEN")),
            amber_rate=float(np.mean(lab == "AMBER")),
        ),
    )
    (MODELS_DIR / "triage_config.json").write_text(json.dumps(cfg, indent=2))
    print(json.dumps({k: cfg[k] for k in ("calibration", "thresholds", "ood", "oof_summary")}, indent=2))
    print(tab)


if __name__ == "__main__":
    main()
