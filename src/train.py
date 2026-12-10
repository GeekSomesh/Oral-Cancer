"""5-fold cross-validated fine-tuning of a pretrained image backbone (timm).

For every fold k the model is trained on the other 4 dev folds for a fixed schedule (no
early stopping, so out-of-fold predictions are not optimistically selected) and the final
EMA weights are saved. Outputs in models/<arch>/:
  fold{k}.pt          weights
  oof.csv             out-of-fold logits for every dev image (used for calibration/thresholds)
  test_logits.csv     logits of every fold model on the held-out test split (used only in evaluate.py)
  history.json        per-epoch metrics, train_config.json

Example:  .venv\\Scripts\\python -I src\\train.py --arch convnext_tiny --epochs 25
"""
from __future__ import annotations

import argparse
import io
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torchvision.transforms.v2 as T
from PIL import Image
from sklearn.metrics import roc_auc_score
from timm.utils import ModelEmaV3
from torch.utils.data import DataLoader, Dataset

from config import DATA_PROCESSED, MODELS_DIR, PROJECT_ROOT, SEED

ARCHS = {
    # name: timm id, base lr, drop_path, extra kwargs
    "effnet_b0": dict(timm_id="efficientnet_b0.ra_in1k", lr=4e-4, drop_path=0.1),
    "effnetv2_s": dict(timm_id="tf_efficientnetv2_s.in21k_ft_in1k", lr=2e-4, drop_path=0.1),
    "convnext_tiny": dict(timm_id="convnext_tiny.fb_in22k_ft_in1k", lr=1e-4, drop_path=0.1),
    "resnet50": dict(timm_id="resnet50.a1_in1k", lr=4e-4, drop_path=0.05),
    "swin_tiny": dict(timm_id="swin_tiny_patch4_window7_224.ms_in22k_ft_in1k", lr=1e-4, drop_path=0.1),
    "dinov2_vits14": dict(timm_id="vit_small_patch14_dinov2.lvd142m", lr=3e-5, drop_path=0.1, dynamic_img=True),
}
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def build_model(arch: str, img_size: int, pretrained: bool = True) -> nn.Module:
    a = ARCHS[arch]
    kw = dict(pretrained=pretrained, num_classes=1, drop_rate=0.3, drop_path_rate=a["drop_path"])
    if a.get("dynamic_img") or "swin" in arch:
        kw["img_size"] = img_size
    model = timm.create_model(a["timm_id"], **kw)
    # timm's EfficientNet init draws head weights from U(-1/sqrt(n_out), ..) = U(-1, 1) when there is a
    # single output -> huge random initial logits. Start every head small and unbiased instead.
    head = model.get_classifier()
    if isinstance(head, nn.Linear):
        nn.init.normal_(head.weight, std=0.01)
        nn.init.zeros_(head.bias)
    return model


def train_transform(size: int):
    return T.Compose([
        # moderate crops only: aggressive crops can cut the lesion out of a "cancer" image
        T.RandomResizedCrop(size, scale=(0.5, 1.0), ratio=(0.75, 1.333), antialias=True),
        T.RandomHorizontalFlip(),
        T.RandomApply([T.RandomRotation(25)], p=0.5),
        T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15, hue=0.02),
        T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.15),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(MEAN, STD),
        T.RandomErasing(p=0.2, scale=(0.02, 0.12)),
    ])


def eval_transform(size: int):
    # squash the whole image to a square: lesions can be anywhere, so no centre crop
    return T.Compose([
        T.Resize((size, size), antialias=True),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(MEAN, STD),
    ])


class ImageBytesDataset(Dataset):
    """Keeps JPEG bytes in RAM (cheap to send to worker processes on Windows)."""

    def __init__(self, paths, labels, transform):
        self.data = [Path(p).read_bytes() for p in paths]
        self.labels = np.asarray(labels, dtype=np.float32)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        img = Image.open(io.BytesIO(self.data[i])).convert("RGB")
        x = T.functional.pil_to_tensor(img)
        return self.transform(x), torch.tensor(self.labels[i])


@torch.no_grad()
def predict_logits(model, loader, device, tta: bool = True) -> np.ndarray:
    model.eval()
    out = []
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(x).float().squeeze(1)
            if tta:
                lg = (lg + model(torch.flip(x, dims=[3])).float().squeeze(1)) / 2
        out.append(lg.cpu())
    return torch.cat(out).numpy()


def metrics_from_logits(y, logits) -> dict:
    p = 1 / (1 + np.exp(-logits))
    eps = 1e-7
    pred = (p >= 0.5).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    return dict(
        auc=float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan"),
        acc=float((pred == y).mean()),
        sens=tp / max(1, tp + fn), spec=tn / max(1, tn + fp),
        logloss=float(-np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))),
        brier=float(np.mean((p - y) ** 2)),
    )


def make_optimizer(model, lr, wd, head_mult=5.0):
    """AdamW; the new classifier head learns faster; no weight decay on norms/biases/tokens."""
    head_ids = {id(p) for p in model.get_classifier().parameters()}
    head_params, decay, no_decay = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) in head_ids:
            head_params.append(p)
        elif p.ndim <= 1 or n.endswith(".bias") or "pos_embed" in n or "cls_token" in n or "reg_token" in n:
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW([
        dict(params=decay, lr=lr, weight_decay=wd),
        dict(params=no_decay, lr=lr, weight_decay=0.0),
        dict(params=head_params, lr=lr * head_mult, weight_decay=1e-4),
    ])


def run_fold(args, df, fold, device, out_dir):
    tr = df[(df.split == "dev") & (df.fold != fold)]
    va = df[(df.split == "dev") & (df.fold == fold)]
    te = df[df.split == "test"]
    paths = lambda d: [PROJECT_ROOT / p for p in d.cache_path]
    ds_tr = ImageBytesDataset(paths(tr), tr.label, train_transform(args.img_size))
    ds_va = ImageBytesDataset(paths(va), va.label, eval_transform(args.img_size))
    ds_te = ImageBytesDataset(paths(te), te.label, eval_transform(args.img_size))
    # worker processes only for the augmented training stream (spawning them is slow on Windows)
    sampler = None
    if args.balance == "source_label":
        # each source keeps its share of every epoch, but within a source cancer / non-cancer are
        # drawn 50/50 -> the source of a photo carries no information about its label
        n_s = tr.groupby("source").uid.transform("size").values
        n_sy = tr.groupby(["source", "label"]).uid.transform("size").values
        w = np.clip(n_s / (2.0 * n_sy), 0.0, args.max_weight)
        w[tr.groupby("source").label.transform("nunique").values < 2] = 1.0
        sampler = torch.utils.data.WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(tr), replacement=True)
    dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=sampler is None, sampler=sampler, drop_last=True,
                       num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
    dl_va = DataLoader(ds_va, batch_size=32, shuffle=False, num_workers=0)
    dl_te = DataLoader(ds_te, batch_size=32, shuffle=False, num_workers=0)

    torch.manual_seed(SEED + fold)
    model = build_model(args.arch, args.img_size).to(device)
    ema = ModelEmaV3(model, decay=args.ema_decay, use_warmup=True)
    opt = make_optimizer(model, args.lr, args.wd, args.head_lr_mult)
    steps_per_epoch = len(dl_tr)
    total = args.epochs * steps_per_epoch
    warm = args.warmup_epochs * steps_per_epoch
    base_lrs = [g["lr"] for g in opt.param_groups]
    crit = nn.BCEWithLogitsLoss()
    hist = []
    step = 0
    for ep in range(args.epochs):
        model.train()
        t0, losses = time.time(), []
        for x, y in dl_tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            # linear warmup, then cosine decay to 1% of the base learning rate
            if step < warm:
                f = (step + 1) / warm
            else:
                f = max(0.01, 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm))))
            for g, b in zip(opt.param_groups, base_lrs):
                g["lr"] = b * f
            y_s = y * (1 - args.label_smoothing) + 0.5 * args.label_smoothing
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = crit(model(x).float().squeeze(1), y_s)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ema.update(model, step=step)
            losses.append(loss.item())
            step += 1
        rec = dict(epoch=ep + 1, train_loss=float(np.mean(losses)), sec=round(time.time() - t0, 1))
        if (ep + 1) % args.eval_every == 0 or ep + 1 == args.epochs:
            m_raw = metrics_from_logits(va.label.values, predict_logits(model, dl_va, device, tta=False))
            m_ema = metrics_from_logits(va.label.values, predict_logits(ema.module, dl_va, device, tta=False))
            rec.update({f"val_{k}": v for k, v in m_raw.items()})
            rec.update({f"ema_val_{k}": v for k, v in m_ema.items()})
        hist.append(rec)
        msg = f"[{args.arch} f{fold}] ep {ep + 1:02d} loss {rec['train_loss']:.4f}"
        if "val_auc" in rec:
            msg += f" | val auc {rec['val_auc']:.4f} ema {rec['ema_val_auc']:.4f} ema-acc {rec['ema_val_acc']:.3f}"
        print(msg + f" ({rec['sec']}s)", flush=True)

    final = ema.module
    torch.save(final.state_dict(), out_dir / f"fold{fold}.pt")
    oof = predict_logits(final, dl_va, device, tta=True)
    test = predict_logits(final, dl_te, device, tta=True)
    m = metrics_from_logits(va.label.values, oof)
    print(f"[{args.arch} f{fold}] FINAL (EMA+TTA) val: " + ", ".join(f"{k} {v:.4f}" for k, v in m.items()), flush=True)
    del model, ema, opt
    torch.cuda.empty_cache()
    return va.uid.values, oof, te.uid.values, test, hist, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=list(ARCHS))
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--warmup-epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--head-lr-mult", type=float, default=5.0)
    ap.add_argument("--ema-decay", type=float, default=0.99)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--folds", type=str, default="0,1,2,3,4")
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--dataset", type=str, default="dataset.csv", help="file in data/processed/")
    ap.add_argument("--balance", choices=["none", "source_label"], default="none")
    ap.add_argument("--max-weight", type=float, default=4.0, help="cap on per-sample sampling weight")
    args = ap.parse_args()
    if args.lr is None:
        args.lr = ARCHS[args.arch]["lr"]

    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    df = pd.read_csv(DATA_PROCESSED / args.dataset)
    name = args.arch + (f"_{args.tag}" if args.tag else "")
    out_dir = MODELS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = vars(args) | dict(timm_id=ARCHS[args.arch]["timm_id"], name=name)
    (out_dir / "train_config.json").write_text(json.dumps(cfg, indent=2))

    folds = [int(f) for f in args.folds.split(",")]
    oof_rows, test_cols, hists, fold_metrics = [], {}, {}, {}
    test_uids = None
    t0 = time.time()
    for k in folds:
        vu, oof, tu, test, hist, m = run_fold(args, df, k, device, out_dir)
        oof_rows.append(pd.DataFrame(dict(uid=vu, fold=k, logit=oof)))
        test_cols[f"logit_f{k}"] = test
        test_uids = tu
        hists[k] = hist
        fold_metrics[k] = m
    oof_df = pd.concat(oof_rows).merge(df[["uid", "label"]], on="uid")
    oof_df.to_csv(out_dir / "oof.csv", index=False)
    pd.DataFrame(dict(uid=test_uids, **test_cols)).merge(df[["uid", "label"]], on="uid").to_csv(out_dir / "test_logits.csv", index=False)
    overall = metrics_from_logits(oof_df.label.values, oof_df.logit.values)
    summary = dict(oof_overall=overall, per_fold=fold_metrics,
                   mean_fold_auc=float(np.mean([m["auc"] for m in fold_metrics.values()])),
                   minutes=round((time.time() - t0) / 60, 1))
    (out_dir / "history.json").write_text(json.dumps(dict(history=hists, summary=summary), indent=2))
    print(f"\n=== {name}: OOF AUC {overall['auc']:.4f} | acc {overall['acc']:.4f} | sens {overall['sens']:.3f} "
          f"| spec {overall['spec']:.3f} | mean fold AUC {summary['mean_fold_auc']:.4f} | {summary['minutes']} min")


if __name__ == "__main__":
    main()
