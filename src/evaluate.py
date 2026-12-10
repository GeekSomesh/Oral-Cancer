"""One-time final evaluation of the complete triage pipeline on the held-out TEST split.

The test images were never used for training, calibration or threshold selection. Every test
image is run through the same code path a user would hit (OralCancerTriage.predict on the
original file), so the numbers include the quality gate and the out-of-distribution check.

Reports (reports/):
  test_predictions.csv   one row per test image
  test_metrics.json      all metrics (with 95% bootstrap confidence intervals)
  RESULTS.md             human-readable summary
  figures/eval_*.png     ROC / PR / calibration / score distribution / triage matrix / robustness ...

Run from the project root:  .venv\\Scripts\\python -I src\\evaluate.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from sklearn.metrics import (average_precision_score, brier_score_loss, matthews_corrcoef,
                             precision_recall_curve, roc_auc_score, roc_curve)
from tqdm import tqdm

from config import DATA_PROCESSED, FIG_DIR, PROJECT_ROOT, REPORTS_DIR, SEED
from triage import OralCancerTriage

IND_COLORS = {"RED": "#c0392b", "AMBER": "#e69b00", "GREEN": "#2b8a3e"}
IND_ORDER = ["RED", "AMBER", "GREEN"]


# ----------------------------------------------------------------------------- metrics
def binary_at(y, p, t):
    pred = (p >= t).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / max(1, tp + fn); spec = tn / max(1, tn + fp)
    ppv = tp / max(1, tp + fp); npv = tn / max(1, tn + fn)
    return dict(threshold=float(t), accuracy=(tp + tn) / len(y), sensitivity=sens, specificity=spec,
                precision_ppv=ppv, npv=npv, f1=2 * ppv * sens / max(1e-9, ppv + sens),
                balanced_accuracy=(sens + spec) / 2, mcc=float(matthews_corrcoef(y, pred)),
                tp=tp, fp=fp, tn=tn, fn=fn)


def ece_score(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def bootstrap(fn, y, p, n=2000, seed=SEED):
    """Stratified bootstrap 95% CI of fn(y, p)."""
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    vals = []
    for _ in range(n):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        vals.append(fn(y[i], p[i]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [float(lo), float(hi)]


def triage_rates(df):
    c, n = df[df.label == 1], df[df.label == 0]
    red, green = df[df.indicator == "RED"], df[df.indicator == "GREEN"]
    return dict(
        n=len(df), n_cancer=len(c), n_non_cancer=len(n),
        cancer_flagged_red=float((c.indicator == "RED").mean()) if len(c) else None,
        cancer_not_green=float((c.indicator != "GREEN").mean()) if len(c) else None,
        cancer_missed_green=float((c.indicator == "GREEN").mean()) if len(c) else None,
        non_cancer_green=float((n.indicator == "GREEN").mean()) if len(n) else None,
        non_cancer_red=float((n.indicator == "RED").mean()) if len(n) else None,
        red_ppv=float(red.label.mean()) if len(red) else None,
        green_npv=float(1 - green.label.mean()) if len(green) else None,
        amber_rate=float((df.indicator == "AMBER").mean()),
        amber_poor_image=float((df.reason == "poor_image_quality").mean()),
        amber_not_oral=float((df.reason == "not_an_oral_cavity_image").mean()),
        amber_uncertain=float((df.reason == "uncertain_model_output").mean()),
    )


# ----------------------------------------------------------------------------- degradations
def degrade(img, kind):
    w, h = img.size
    return {
        "strong blur": lambda: img.filter(ImageFilter.GaussianBlur(radius=max(w, h) / 100)),
        "under-exposed": lambda: ImageEnhance.Brightness(img).enhance(0.2),
        "over-exposed": lambda: ImageEnhance.Brightness(img).enhance(2.8),
        "haze / low contrast": lambda: ImageEnhance.Contrast(img).enhance(0.2),
        "grayscale": lambda: ImageOps.grayscale(img).convert("RGB"),
        "tiny thumbnail": lambda: img.resize((max(1, int(w * 100 / min(w, h))), max(1, int(h * 100 / min(w, h))))),
    }[kind]()


def ood_images():
    from skimage import data as skdata

    out = {}
    for n in ["astronaut", "chelsea", "coffee", "rocket", "retina", "immunohistochemistry", "hubble_deep_field",
              "camera", "page", "text", "coins", "moon", "brick", "grass", "gravel", "cell", "horse", "logo",
              "colorwheel", "microaneurysms"]:
        try:
            a = getattr(skdata, n)()
        except Exception:
            continue
        if a.dtype == bool:
            a = a.astype(np.uint8) * 255
        if a.dtype != np.uint8:
            a = (255 * (a.astype(float) - a.min()) / max(1e-6, a.max() - a.min())).astype(np.uint8)
        im = Image.fromarray(a)
        if im.mode == "RGBA":
            im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im)
        out[n] = im.convert("RGB")
    rng = np.random.default_rng(0)
    out["random noise"] = Image.fromarray(rng.integers(0, 255, (480, 640, 3), dtype=np.uint8))
    out["flat skin-tone"] = Image.new("RGB", (640, 480), (224, 172, 150))
    return out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robustness-n", type=int, default=250, help="test images used per degradation")
    args = ap.parse_args()
    t0 = time.time()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ds = pd.read_csv(DATA_PROCESSED / "dataset.csv")
    test = ds[ds.split == "test"].reset_index(drop=True)
    engine = OralCancerTriage()
    cfg = engine.cfg
    t_green, t_red = cfg["thresholds"]["t_green"], cfg["thresholds"]["t_red"]

    # ------------------------------------------------------------------ predictions on the test split
    rows = []
    for r in tqdm(test.itertuples(), total=len(test), desc="test", mininterval=10):
        res = engine.predict(PROJECT_ROOT / r.rel_path)
        rows.append(dict(uid=r.uid, rel_path=r.rel_path, source=r.source, category=r.category, label=r.label,
                         indicator=res["indicator"], reason=res["reason"], score=res["malignant_like_score"],
                         score_reliable=res["score_reliable"], oral_similarity=res["oral_image_similarity"],
                         issues=" | ".join(res["image_issues"])))
    pred = pd.DataFrame(rows)
    pred.to_csv(REPORTS_DIR / "test_predictions.csv", index=False)
    y, p = pred.label.values.astype(int), pred.score.values.astype(float)

    # ------------------------------------------------------------------ A. score-level metrics
    auc = float(roc_auc_score(y, p)); ap_ = float(average_precision_score(y, p))
    score_metrics = dict(
        roc_auc=auc, roc_auc_ci=bootstrap(roc_auc_score, y, p),
        pr_auc=ap_, pr_auc_ci=bootstrap(average_precision_score, y, p),
        brier=float(brier_score_loss(y, p)), ece=ece_score(y, p),
        prevalence=float(y.mean()),
        at_0_5=binary_at(y, p, 0.5),
        at_t_red=binary_at(y, p, t_red),
        at_t_green=binary_at(y, p, t_green),
    )
    for key, t in [("at_0_5", 0.5), ("at_t_red", t_red), ("at_t_green", t_green)]:
        score_metrics[key]["sensitivity_ci"] = bootstrap(lambda a, b, t=t: ((b >= t) & (a == 1)).sum() / max(1, (a == 1).sum()), y, p)
        score_metrics[key]["specificity_ci"] = bootstrap(lambda a, b, t=t: ((b < t) & (a == 0)).sum() / max(1, (a == 0).sum()), y, p)
    per_source = {}
    for s, g in pred.groupby("source"):
        d = dict(n=len(g), n_cancer=int(g.label.sum()))
        if g.label.nunique() == 2:
            d["roc_auc"] = float(roc_auc_score(g.label, g.score))
            d["roc_auc_ci"] = bootstrap(roc_auc_score, g.label.values.astype(int), g.score.values) if min(g.label.sum(), (1 - g.label).sum()) >= 5 else None
        d.update(binary_at(g.label.values.astype(int), g.score.values, 0.5))
        per_source[s] = d

    # ------------------------------------------------------------------ B. triage-level metrics
    triage_all = triage_rates(pred)
    accepted = pred[pred.score_reliable]
    triage_accepted = triage_rates(accepted)
    triage_by_source = {s: triage_rates(g) for s, g in pred.groupby("source")}
    triage_table = pd.crosstab(pred.label.map({1: "cancer", 0: "non_cancer"}), pred.indicator).reindex(columns=IND_ORDER, fill_value=0)

    # ------------------------------------------------------------------ C. robustness to bad photos
    rob_rows = []
    sub = test.sample(min(args.robustness_n, len(test)), random_state=SEED)
    for r in tqdm(sub.itertuples(), total=len(sub), desc="robustness", mininterval=10):
        img = Image.open(PROJECT_ROOT / r.cache_path).convert("RGB")
        for kind in ["strong blur", "under-exposed", "over-exposed", "haze / low contrast", "grayscale", "tiny thumbnail"]:
            res = engine.predict(degrade(img, kind))
            rob_rows.append(dict(kind=kind, label=r.label, indicator=res["indicator"], reason=res["reason"]))
    rob = pd.DataFrame(rob_rows)
    robustness = (rob.assign(amber=rob.indicator == "AMBER", amber_quality=rob.reason == "poor_image_quality")
                  .groupby("kind")[["amber", "amber_quality"]].mean())
    rob_cancer_green = rob[rob.label == 1].groupby("kind").apply(lambda g: float((g.indicator == "GREEN").mean()))

    # ------------------------------------------------------------------ D. non-oral images
    ood = {n: engine.predict(im) for n, im in ood_images().items()}
    ood_df = pd.DataFrame([dict(image=n, indicator=r["indicator"], reason=r["reason"],
                                oral_similarity=r["oral_image_similarity"]) for n, r in ood.items()])
    ood_df.to_csv(REPORTS_DIR / "ood_predictions.csv", index=False)

    # ------------------------------------------------------------------ E. OPMD photos (never trained on)
    opmd_path = DATA_PROCESSED / "opmd.csv"
    opmd_summary = None
    if opmd_path.exists():
        opmd = pd.read_csv(opmd_path)
        if len(opmd):
            orows = []
            for r in tqdm(opmd.itertuples(), total=len(opmd), desc="opmd", mininterval=10):
                res = engine.predict(PROJECT_ROOT / r.rel_path)  # same code path as a user's photo
                orows.append(dict(uid=r.uid, source=r.source, indicator=res["indicator"], reason=res["reason"],
                                  score=res["malignant_like_score"]))
            opmd_pred = pd.DataFrame(orows)
            opmd_pred.to_csv(REPORTS_DIR / "opmd_predictions.csv", index=False)
            opmd_summary = dict(n=len(opmd_pred), **{k: float(v) for k, v in opmd_pred.indicator.value_counts(normalize=True).items()},
                                median_score=float(opmd_pred.score.median()))
            # reference: Sri Lankan healthy / benign / cancer test images
            ref = pred[pred.source == "srilanka"].groupby("category").score.median().to_dict()
            opmd_summary["reference_median_scores_srilanka_test"] = {k: float(v) for k, v in ref.items()}

    # ------------------------------------------------------------------ figures
    make_figures(pred, y, p, t_green, t_red, auc, ap_, per_source, triage_table, robustness, ood_df,
                 opmd_path if opmd_summary else None)

    metrics = dict(
        n_test=len(pred), models=[m["name"] for m in cfg["models"]], thresholds=dict(t_green=t_green, t_red=t_red),
        score_level=score_metrics, per_source=per_source,
        triage_all_test_images=triage_all, triage_accepted_images_only=triage_accepted,
        triage_by_source=triage_by_source,
        triage_table=triage_table.to_dict(),
        robustness_amber_rate=robustness.to_dict(),
        robustness_cancer_called_green=rob_cancer_green.to_dict(),
        ood_amber_rate=float((ood_df.indicator == "AMBER").mean()), ood_n=len(ood_df),
        opmd=opmd_summary,
        oof_reference=cfg.get("oof_summary"),
        minutes=round((time.time() - t0) / 60, 1),
    )
    (REPORTS_DIR / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    write_markdown(metrics, triage_table)
    print(json.dumps({k: metrics[k] for k in ("n_test", "thresholds", "triage_all_test_images")}, indent=2))
    print(f"TEST ROC-AUC {auc:.4f} {score_metrics['roc_auc_ci']} | PR-AUC {ap_:.4f} | "
          f"acc@0.5 {score_metrics['at_0_5']['accuracy']:.4f} | sens@0.5 {score_metrics['at_0_5']['sensitivity']:.4f} | "
          f"spec@0.5 {score_metrics['at_0_5']['specificity']:.4f}")
    print(triage_table)


def make_figures(pred, y, p, t_green, t_red, auc, ap_, per_source, triage_table, robustness, ood_df, opmd_path):
    sns.set_theme(style="whitegrid", context="notebook")
    # ROC + PR
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    fpr, tpr, _ = roc_curve(y, p)
    axes[0].plot(fpr, tpr, color="#1f4e79", lw=2.2, label=f"all test images (AUC {auc:.3f})")
    for s, g in pred.groupby("source"):
        if g.label.nunique() == 2 and len(g) >= 20:
            f2, t2, _ = roc_curve(g.label, g.score)
            axes[0].plot(f2, t2, lw=1, alpha=.8, label=f"{s} (AUC {roc_auc_score(g.label, g.score):.3f}, n={len(g)})")
    axes[0].plot([0, 1], [0, 1], "k:", lw=1)
    for t, c, n in [(t_red, IND_COLORS["RED"], "RED cut-off"), (t_green, IND_COLORS["GREEN"], "GREEN cut-off")]:
        axes[0].scatter(((p >= t) & (y == 0)).sum() / (y == 0).sum(), ((p >= t) & (y == 1)).sum() / (y == 1).sum(),
                        s=80, color=c, zorder=5, edgecolor="k", label=n)
    axes[0].set(xlabel="1 - specificity", ylabel="sensitivity", title="ROC curve - held-out test split")
    axes[0].legend(fontsize=8, loc="lower right")
    prec, rec, _ = precision_recall_curve(y, p)
    axes[1].plot(rec, prec, color="#1f4e79", lw=2.2, label=f"AP {ap_:.3f}")
    axes[1].axhline(y.mean(), color="k", ls=":", lw=1, label=f"prevalence {y.mean():.2f}")
    axes[1].set(xlabel="recall (sensitivity)", ylabel="precision (PPV)", title="Precision-recall curve", ylim=(0, 1.02))
    axes[1].legend()
    plt.tight_layout(); plt.savefig(FIG_DIR / "eval_roc_pr.png", dpi=130); plt.close()

    # score distribution with triage zones
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ax.axvspan(0, t_green, color=IND_COLORS["GREEN"], alpha=.08)
    ax.axvspan(t_green, t_red, color=IND_COLORS["AMBER"], alpha=.10)
    ax.axvspan(t_red, 1, color=IND_COLORS["RED"], alpha=.08)
    sns.histplot(pred, x="score", hue=pred.label.map({1: "cancer", 0: "non_cancer"}), bins=50, stat="count",
                 element="step", palette={"cancer": "#c0392b", "non_cancer": "#3b6fb6"}, ax=ax)
    for t in (t_green, t_red):
        ax.axvline(t, color="k", ls="--", lw=1)
    ax.text(t_green / 2, ax.get_ylim()[1] * .92, "GREEN", ha="center", color=IND_COLORS["GREEN"], weight="bold")
    ax.text((t_green + t_red) / 2, ax.get_ylim()[1] * .92, "AMBER", ha="center", color=IND_COLORS["AMBER"], weight="bold")
    ax.text((t_red + 1) / 2, ax.get_ylim()[1] * .92, "RED", ha="center", color=IND_COLORS["RED"], weight="bold")
    ax.set(xlabel="calibrated malignant-like score", title="Test-set score distribution and triage zones", xlim=(0, 1))
    plt.tight_layout(); plt.savefig(FIG_DIR / "eval_score_zones.png", dpi=130); plt.close()

    # calibration
    fig, ax = plt.subplots(figsize=(5.2, 5))
    bins = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
    mp = [p[idx == b].mean() for b in range(10) if (idx == b).sum() >= 5]
    my = [y[idx == b].mean() for b in range(10) if (idx == b).sum() >= 5]
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.plot(mp, my, "o-", color="#1f4e79")
    ax.set(xlabel="predicted score", ylabel="observed cancer fraction", title=f"Calibration (ECE {ece_score(y, p):.3f})")
    plt.tight_layout(); plt.savefig(FIG_DIR / "eval_calibration.png", dpi=130); plt.close()

    # triage matrix
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    pct = triage_table.div(triage_table.sum(1), axis=0) * 100
    annot = triage_table.astype(str) + "\n(" + pct.round(1).astype(str) + "%)"
    sns.heatmap(pct, annot=annot, fmt="", cmap="Blues", cbar=False, ax=ax, vmin=0, vmax=100)
    ax.set(xlabel="indicator", ylabel="true class", title="Triage outcome on the test split (row %)")
    plt.tight_layout(); plt.savefig(FIG_DIR / "eval_triage_matrix.png", dpi=130); plt.close()

    # per-source AUC
    ps = pd.DataFrame(per_source).T
    ps = ps[ps.roc_auc.notna()] if "roc_auc" in ps else ps
    if len(ps):
        fig, ax = plt.subplots(figsize=(8, 3.6))
        ax.barh(ps.index, ps.roc_auc.astype(float), color="#5b7db1")
        for i, (s, r) in enumerate(ps.iterrows()):
            ci = r.get("roc_auc_ci")
            if isinstance(ci, list):
                ax.plot(ci, [i, i], color="k", lw=1.5)
            ax.text(0.505, i, f"n={int(r.n)} ({int(r.n_cancer)} cancer)", va="center", fontsize=8, color="white")
        ax.set(xlim=(0.5, 1.0), xlabel="ROC-AUC (95% CI)", title="Discrimination within each source (test split)")
        plt.tight_layout(); plt.savefig(FIG_DIR / "eval_per_source_auc.png", dpi=130); plt.close()

    # robustness
    fig, ax = plt.subplots(figsize=(8, 3.6))
    (robustness.amber * 100).plot.barh(ax=ax, color="#e69b00")
    ax.bar_label(ax.containers[0], fmt="%.0f%%")
    ax.set(xlim=(0, 110), xlabel="% of degraded test photos returned as AMBER",
           title=f"Robustness: bad photos -> AMBER (non-oral images: {(ood_df.indicator == 'AMBER').mean():.0%} AMBER)")
    plt.tight_layout(); plt.savefig(FIG_DIR / "eval_robustness.png", dpi=130); plt.close()


def fmt(v, pct=True):
    if v is None:
        return "-"
    return f"{100 * v:.1f}%" if pct else f"{v:.3f}"


def write_markdown(m, triage_table):
    s = m["score_level"]
    lines = [
        "# Test-set results (held-out, never used for training or threshold selection)",
        "",
        f"Models: {', '.join(m['models'])} | test images: {m['n_test']} | thresholds: GREEN < {m['thresholds']['t_green']:.3f} <= AMBER < {m['thresholds']['t_red']:.3f} <= RED",
        "",
        "## Score-level discrimination",
        "",
        "| metric | value | 95% CI |",
        "|---|---|---|",
        f"| ROC-AUC | {s['roc_auc']:.3f} | {s['roc_auc_ci'][0]:.3f} - {s['roc_auc_ci'][1]:.3f} |",
        f"| PR-AUC (average precision) | {s['pr_auc']:.3f} | {s['pr_auc_ci'][0]:.3f} - {s['pr_auc_ci'][1]:.3f} |",
        f"| Brier score | {s['brier']:.3f} | |",
        f"| Expected calibration error | {s['ece']:.3f} | |",
        "",
        "| operating point | sensitivity | specificity | PPV | NPV | accuracy | F1 | MCC |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key, name in [("at_0_5", "score >= 0.5"), ("at_t_red", "RED cut-off"), ("at_t_green", "not-GREEN cut-off")]:
        b = s[key]
        lines.append(f"| {name} ({b['threshold']:.3f}) | {fmt(b['sensitivity'])} ({fmt(b['sensitivity_ci'][0])}-{fmt(b['sensitivity_ci'][1])}) | "
                     f"{fmt(b['specificity'])} ({fmt(b['specificity_ci'][0])}-{fmt(b['specificity_ci'][1])}) | {fmt(b['precision_ppv'])} | "
                     f"{fmt(b['npv'])} | {fmt(b['accuracy'])} | {b['f1']:.3f} | {b['mcc']:.3f} |")
    t = m["triage_all_test_images"]
    lines += [
        "",
        "## Triage outcome (all test images, quality gate and OOD check included)",
        "",
        "| true class | RED | AMBER | GREEN |",
        "|---|---|---|---|",
    ]
    for cls, row in triage_table.iterrows():
        tot = row.sum()
        lines.append(f"| {cls} | " + " | ".join(f"{int(row[c])} ({100 * row[c] / tot:.1f}%)" for c in IND_ORDER) + " |")
    lines += [
        "",
        f"* cancers flagged RED: **{fmt(t['cancer_flagged_red'])}**; cancers not cleared as GREEN (RED or AMBER): **{fmt(t['cancer_not_green'])}**; cancers called GREEN: **{fmt(t['cancer_missed_green'])}**",
        f"* non-cancers called GREEN: **{fmt(t['non_cancer_green'])}**; non-cancers flagged RED: **{fmt(t['non_cancer_red'])}**",
        f"* PPV of RED: **{fmt(t['red_ppv'])}**; NPV of GREEN: **{fmt(t['green_npv'])}**",
        f"* AMBER rate: {fmt(t['amber_rate'])} (poor image {fmt(t['amber_poor_image'])}, not an oral photo {fmt(t['amber_not_oral'])}, uncertain score {fmt(t['amber_uncertain'])})",
        "",
        "## Per-source discrimination (test split)",
        "",
        "| source | n | cancers | ROC-AUC | sensitivity@0.5 | specificity@0.5 |",
        "|---|---|---|---|---|---|",
    ]
    for src, d in m["per_source"].items():
        lines.append(f"| {src} | {d['n']} | {d['n_cancer']} | {d.get('roc_auc', float('nan')):.3f} | {fmt(d['sensitivity'])} | {fmt(d['specificity'])} |")
    lines += ["", "## Robustness (synthetically degraded test photos -> AMBER)", "", "| degradation | AMBER | cancer photos called GREEN |", "|---|---|---|"]
    for k, v in m["robustness_amber_rate"]["amber"].items():
        lines.append(f"| {k} | {fmt(v)} | {fmt(m['robustness_cancer_called_green'].get(k))} |")
    lines += ["", f"Non-oral images (scikit-image samples, noise, flat colour): **{fmt(m['ood_amber_rate'])} AMBER** (n={m['ood_n']})."]
    if m["opmd"]:
        o = m["opmd"]
        lines += ["", "## Oral potentially malignant disorders (never used in training)", "",
                  f"n={o['n']}: RED {fmt(o.get('RED', 0))}, AMBER {fmt(o.get('AMBER', 0))}, GREEN {fmt(o.get('GREEN', 0))}; median score {o['median_score']:.3f} "
                  f"(Sri Lankan test medians: {', '.join(f'{k} {v:.3f}' for k, v in o['reference_median_scores_srilanka_test'].items())})."]
    (REPORTS_DIR / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
