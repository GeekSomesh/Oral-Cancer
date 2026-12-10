"""Frozen DINOv2 ViT-S/14 image embeddings.

Used for (a) near-duplicate detection, (b) EDA visualisation (t-SNE) and (c) the
out-of-distribution check at inference ("does this look like an oral-cavity photo at all?").
The weights are exported once to models/ so inference works offline.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image

from config import MODELS_DIR

DINO_NAME = "vit_small_patch14_dinov2.lvd142m"
DINO_SIZE = 224
DINO_FILE = MODELS_DIR / "dinov2_vits14_224.pth"


def load_dinov2(device: str | torch.device = "cuda", weights: Path | None = DINO_FILE):
    if weights is not None and Path(weights).exists():
        model = timm.create_model(DINO_NAME, pretrained=False, num_classes=0, img_size=DINO_SIZE)
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    else:
        model = timm.create_model(DINO_NAME, pretrained=True, num_classes=0, img_size=DINO_SIZE)
        if weights is not None:
            Path(weights).parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), weights)
    return model.to(device).eval()


def _preprocess(img: Image.Image) -> torch.Tensor:
    img = img.convert("RGB").resize((DINO_SIZE, DINO_SIZE), Image.Resampling.BICUBIC)
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (x - mean) / std


@torch.no_grad()
def embed_images(images, model, device="cuda", batch_size: int = 64) -> np.ndarray:
    """images: iterable of PIL images -> L2-normalised (N, 384) float32 embeddings."""
    out, batch = [], []
    for im in images:
        batch.append(_preprocess(im))
        if len(batch) == batch_size:
            out.append(model(torch.stack(batch).to(device)).float().cpu())
            batch = []
    if batch:
        out.append(model(torch.stack(batch).to(device)).float().cpu())
    emb = torch.nn.functional.normalize(torch.cat(out), dim=1)
    return emb.numpy().astype(np.float32)
