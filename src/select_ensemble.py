"""Choose the final ensemble from out-of-fold (dev-split) predictions only — the test split is never read.

Every combination of the given models is scored by the ROC-AUC of its averaged out-of-fold logits (each dev photo
is predicted by the fold model that did not train on it). Selection rule, fixed before the last model finished
training: the highest OOF AUC, where an additional model must add at least --min-gain (default 0.001) AUC.
Averaging more independently trained models costs inference time but adds no overfitting risk, so the tolerance
only drops members that contribute nothing.

The table also reports what the RED / GREEN cut-offs depend on (specificity at 95 % sensitivity, sensitivity at
95 % specificity, the resulting AMBER share) and the AUC within every source.

    python src/select_ensemble.py --models convnext_tiny_full224 resnet50_full224 effnetv2_s_full224
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from calibrate import load_oof
from config import DATA_PROCESSED, REPORTS_DIR

SOURCES = ["chandrashekar", "photomoci", "srilanka", "zaidpy_v1", "zaidpy_v2", "shivam"]


def triage_points(y: np.ndarray, s: np.ndarray, sens: float = 0.95, spec: float = 0.95) -> dict:
    """Operating points used by the triage cut-offs (same quantile rule as calibrate.choose_thresholds)."""
    pos, neg = np.sort(s[y == 1]), np.sort(s[y == 0])
    t_green = pos[int(np.floor((1 - sens) * len(pos)))]
    t_red = neg[min(len(neg) - 1, int(np.ceil(spec * len(neg))) - 1)]
    return {"spec@95sens": float(np.mean(neg < t_green)), "sens@95spec": float(np.mean(pos > t_red)),
            "amber_share": float(np.mean((s >= t_green) & (s <= t_red)))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, help="candidate model folders under models/")
    ap.add_argument("--min-gain", type=float, default=0.001, help="AUC an additional model must add")
    args = ap.parse_args()

    source = pd.read_csv(DATA_PROCESSED / "dataset.csv").set_index("uid")["source"]
    rows = []
    for k in range(1, len(args.models) + 1):
        for combo in itertools.combinations(args.models, k):
            oof = load_oof(list(combo))
            y, s = oof.label.values, oof.logit.values
            src = source.loc[oof.uid].values
            row = {"models": " + ".join(combo), "n_models": k, "n_photos": len(oof), "oof_auc": roc_auc_score(y, s)}
            row.update(triage_points(y, s))
            for so in SOURCES:
                m = src == so
                if m.any() and len(np.unique(y[m])) == 2:
                    row[so] = roc_auc_score(y[m], s[m])
            row["mean_within_source"] = float(np.mean([row[so] for so in SOURCES if so in row]))
            rows.append(row)

    res = pd.DataFrame(rows).sort_values("oof_auc", ascending=False).reset_index(drop=True)
    best = res.oof_auc.max()
    chosen = res[res.oof_auc >= best - args.min_gain].sort_values(["n_models", "oof_auc"], ascending=[True, False]).iloc[0]
    res["selected"] = res.models == chosen.models
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    res.to_csv(REPORTS_DIR / "ensemble_selection.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(res.drop(columns="n_photos").round(4).to_string(index=False))
    print(f"\nbest OOF AUC {best:.4f}; selected OOF AUC {chosen.oof_auc:.4f} ({chosen.n_models} models)")
    print("SELECTED:", " ".join(chosen.models.split(" + ")))


if __name__ == "__main__":
    main()
