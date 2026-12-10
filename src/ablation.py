"""Ablation: does the extra (clinical) data help?

Step 1  `python src/ablation.py make`
        writes data/processed/dataset_ablation_brief.csv: the final split, but the dev (training) part is
        restricted to photos that exist in the two datasets of the project brief (zaidpy, shivam). The test
        part is unchanged, so both models are scored on exactly the same held-out photos.
Step 2  train the same architecture / settings on it, e.g.
        `python src/train.py --arch convnext_tiny --dataset dataset_ablation_brief.csv --tag brief224 ...`
Step 3  `python src/ablation.py report --full <model> --brief <model>`
        compares the two on the test split (overall, brief-dataset photos, clinical-source photos) with a
        paired bootstrap of the AUC difference, and writes reports/ablation.json.

AUC is used because it does not depend on a calibration or threshold chosen for either model.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from config import DATA_PROCESSED, MODELS_DIR, REPORTS_DIR, SEED

BRIEF_SOURCES = ("zaidpy_v1", "zaidpy_v2", "shivam")


def in_brief(group_sources: pd.Series) -> pd.Series:
    return group_sources.fillna("").apply(lambda s: any(b in s.split("+") for b in BRIEF_SOURCES))


def make():
    ds = pd.read_csv(DATA_PROCESSED / "dataset.csv")
    keep = (ds.split == "test") | in_brief(ds.group_sources)
    out = ds[keep].copy()
    out.to_csv(DATA_PROCESSED / "dataset_ablation_brief.csv", index=False)
    dev = out[out.split == "dev"]
    print(f"brief-only dev photos: {len(dev)} (of {int((ds.split == 'dev').sum())}) | test photos: {int((out.split == 'test').sum())}")
    print(pd.crosstab(dev.fold, dev.label))


def mean_test_logit(model: str) -> pd.DataFrame:
    t = pd.read_csv(MODELS_DIR / model / "test_logits.csv")
    cols = [c for c in t.columns if c.startswith("logit_f")]
    return pd.DataFrame(dict(uid=t.uid, logit=t[cols].mean(1), label=t.label))


def paired_bootstrap(y, a, b, n=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    idx_pos, idx_neg = np.where(y == 1)[0], np.where(y == 0)[0]
    diffs = []
    for _ in range(n):
        i = np.concatenate([rng.choice(idx_pos, len(idx_pos)), rng.choice(idx_neg, len(idx_neg))])
        diffs.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    return np.percentile(diffs, [2.5, 97.5]), float(np.mean(np.array(diffs) <= 0))


def report(full: str, brief: str):
    ds = pd.read_csv(DATA_PROCESSED / "dataset.csv").set_index("uid")
    f, b = mean_test_logit(full), mean_test_logit(brief)
    m = f.merge(b[["uid", "logit"]], on="uid", suffixes=("_full", "_brief"))
    m["brief_photo"] = in_brief(ds.loc[m.uid, "group_sources"]).values
    subsets = {
        "all test photos": np.ones(len(m), bool),
        "photos from the brief datasets (zaidpy, shivam)": m.brief_photo.values,
        "photos only in the clinical sources": ~m.brief_photo.values,
    }
    rows = []
    for name, mask in subsets.items():
        s = m[mask]
        y = s.label.values.astype(int)
        if len(np.unique(y)) < 2:
            continue
        ci, p = paired_bootstrap(y, s.logit_full.values, s.logit_brief.values)
        rows.append({
            "test subset": name, "n": int(len(s)), "cancer": int(y.sum()),
            "AUC trained on all data": roc_auc_score(y, s.logit_full),
            "AUC trained on brief datasets only": roc_auc_score(y, s.logit_brief),
            "difference": roc_auc_score(y, s.logit_full) - roc_auc_score(y, s.logit_brief),
            "95% CI of difference": f"[{ci[0]:+.3f}, {ci[1]:+.3f}]",
            "bootstrap P(diff <= 0)": p,
        })
    tab = pd.DataFrame(rows)
    print(tab.round(4).to_string(index=False))
    note = (f"Same architecture and training recipe; '{full}' was trained on the full multi-source dev split, "
            f"'{brief}' only on its photos that come from the two datasets of the project brief. Both are the "
            "mean logit of their 5 fold models on the same held-out test photos (horizontal-flip TTA).")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "ablation.json").write_text(json.dumps(dict(full=full, brief=brief, table=rows, note=note), indent=2))
    print("\n" + note)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("make")
    r = sub.add_parser("report")
    r.add_argument("--full", required=True)
    r.add_argument("--brief", required=True)
    a = ap.parse_args()
    make() if a.cmd == "make" else report(a.full, a.brief)
