"""Inference engine: RGB oral-cavity photo -> RED / AMBER / GREEN indicator + required response.

Decision logic (configuration in models/triage_config.json, produced by calibrate.py):

  1. Image-quality gate  (resolution, exposure, contrast, blur, colour)  -> fail: AMBER "recapture"
  2. Out-of-distribution (does it look like an oral-cavity photo at all?) -> fail: AMBER "recapture"
  3. Ensemble of fine-tuned CNN fold models (+ horizontal-flip TTA) -> Platt-calibrated score p
        p >= t_red            -> RED    (malignant-like pattern / referral flag)
        t_green <= p < t_red  -> AMBER  (uncertain output -> expert review)
        p <  t_green          -> GREEN  (lower model score on an accepted image)
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore", message="Attempting to run cuBLAS, but there was no current CUDA context")

import numpy as np
import torch
from PIL import Image

from config import DISCLAIMER, MODELS_DIR, TRIAGE
from data_utils import load_rgb
from embeddings import embed_images, load_dinov2
from quality import QualityThresholds, quality_gate, quality_metrics
from train import build_model, eval_transform

LOAD_MAX_SIDE = 1024  # same as prepare_data.py

GUIDANCE = {
    "RED": [
        "Arrange an in-person examination by a dentist, oral-medicine specialist or doctor soon (ideally within 2 weeks).",
        "Only a clinical examination and, if needed, a biopsy can confirm or exclude cancer.",
        "Bring this image and note how long the lesion has been present and any pain, bleeding or numbness.",
    ],
    "AMBER_QUALITY": [
        "Retake the photo: good lighting, steady hands, lesion in focus and filling most of the frame.",
        "If you cannot get a clear photo, ask a dentist or doctor to look at the area directly.",
    ],
    "AMBER_OOD": [
        "The picture does not look like a close-up of the mouth, lips or tongue. Retake it showing the area of concern.",
    ],
    "AMBER_UNCERTAIN": [
        "The model is not confident either way. Request an expert (dentist / oral-medicine) review of the image or the mouth.",
        "If the lesion persists for more than 2 weeks, get it examined in person regardless.",
    ],
    "GREEN": [
        "No malignant-like pattern was flagged in this image, but this does NOT mean the mouth is healthy or cancer-free.",
        "Keep monitoring: any ulcer, red or white patch, lump or sore that does not heal within 2 weeks needs a clinical check.",
        "Risk factors (tobacco, areca nut / gutka, alcohol) warrant regular dental screening even with a GREEN result.",
    ],
}


class OralCancerTriage:
    def __init__(self, models_dir: str | Path = MODELS_DIR, device: str | None = None):
        self.models_dir = Path(models_dir)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.cfg = json.loads((self.models_dir / "triage_config.json").read_text())
        self.th = self.cfg["thresholds"]
        self.cal = self.cfg["calibration"]
        self.qth = QualityThresholds(**self.cfg["quality"])
        self.members = []  # (model, transform)
        for m in self.cfg["models"]:
            tf = eval_transform(m["img_size"])
            for k in m["folds"]:
                net = build_model(m["arch"], m["img_size"], pretrained=False)
                sd = torch.load(self.models_dir / m["name"] / f"fold{k}.pt", map_location="cpu", weights_only=True)
                net.load_state_dict(sd)
                self.members.append((net.to(self.device).eval(), tf, m["name"]))
        self.dino = load_dinov2(self.device, weights=self.models_dir / "dinov2_vits14_224.pth")
        self.ood_ref = torch.from_numpy(np.load(self.models_dir / self.cfg["ood"]["reference"]).astype(np.float32)).to(self.device)

    # ------------------------------------------------------------------ model parts
    @torch.no_grad()
    def _logits(self, img: Image.Image) -> np.ndarray:
        x0 = torch.from_numpy(np.array(img.convert("RGB"))).permute(2, 0, 1)  # uint8 CHW (writable copy)
        out, cache = [], {}
        for net, tf, name in self.members:
            key = id(tf)
            if key not in cache:
                x = tf(x0).unsqueeze(0)
                cache[key] = torch.cat([x, torch.flip(x, dims=[3])]).to(self.device)  # original + mirrored view
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                lg = net(cache[key]).float().mean()  # horizontal-flip TTA in one batched pass
            out.append(lg.item())
        return np.array(out)

    def _calibrate(self, logit: float) -> float:
        return float(1 / (1 + np.exp(-(self.cal["a"] * logit + self.cal["b"]))))

    @torch.no_grad()
    def _ood_similarity(self, img: Image.Image) -> float:
        e = torch.from_numpy(embed_images([img], self.dino, device=self.device)).to(self.device)
        sims = (self.ood_ref @ e.T).squeeze(1)
        return float(torch.topk(sims, self.cfg["ood"]["k"]).values.mean())

    # ------------------------------------------------------------------ public API
    def predict(self, image: str | Path | Image.Image) -> dict:
        # files are decoded exactly like the training images (EXIF orientation, <= 1024 px, fast JPEG draft mode)
        truncated = False
        if isinstance(image, Image.Image):
            img = image
        else:
            try:
                img = load_rgb(image, max_side=LOAD_MAX_SIDE)
            except OSError as e:
                if "truncated" not in str(e):
                    raise
                img = load_rgb(image, max_side=LOAD_MAX_SIDE, allow_truncated=True)
                truncated = True
        img = img.convert("RGB")
        if max(img.size) > LOAD_MAX_SIDE:
            img = img.copy()
            img.thumbnail((LOAD_MAX_SIDE, LOAD_MAX_SIDE), Image.Resampling.BICUBIC)
        q = quality_metrics(img)
        issues = quality_gate(q, self.qth)
        if truncated:
            issues = ["The image file is incomplete (truncated): part of the photo is missing. Re-save or retake it."] + issues
        ood_sim = self._ood_similarity(img)
        is_ood = ood_sim < self.cfg["ood"]["min_mean_similarity"]
        member_logits = self._logits(img)
        p = self._calibrate(float(member_logits.mean()))
        member_p = [self._calibrate(float(v)) for v in member_logits]

        if issues:
            indicator, reason, guidance = "AMBER", "poor_image_quality", GUIDANCE["AMBER_QUALITY"]
        elif is_ood:
            indicator, reason, guidance = "AMBER", "not_an_oral_cavity_image", GUIDANCE["AMBER_OOD"]
            issues = ["Image content does not resemble the oral-cavity photos the model was trained on."]
        elif p >= self.th["t_red"]:
            indicator, reason, guidance = "RED", "high_model_score", GUIDANCE["RED"]
        elif p < self.th["t_green"]:
            indicator, reason, guidance = "GREEN", "low_model_score", GUIDANCE["GREEN"]
        else:
            indicator, reason, guidance = "AMBER", "uncertain_model_output", GUIDANCE["AMBER_UNCERTAIN"]

        return dict(
            indicator=indicator,
            research_meaning=TRIAGE[indicator]["research_meaning"],
            required_response=TRIAGE[indicator]["required_response"],
            reason=reason,
            guidance=guidance,
            image_issues=issues,
            malignant_like_score=round(p, 4),
            score_reliable=not issues and not is_ood,
            member_score_range=[round(min(member_p), 4), round(max(member_p), 4)],
            thresholds=dict(green_below=round(self.th["t_green"], 4), red_at_or_above=round(self.th["t_red"], 4)),
            oral_image_similarity=round(ood_sim, 4),
            quality=dict((k, round(v, 3) if isinstance(v, float) else v) for k, v in q.items()),
            disclaimer=DISCLAIMER,
        )

    def unreadable_result(self, error: str) -> dict:
        """Result for a file that cannot be decoded as an image -> AMBER (recapture)."""
        return dict(
            indicator="AMBER",
            research_meaning=TRIAGE["AMBER"]["research_meaning"],
            required_response=TRIAGE["AMBER"]["required_response"],
            reason="unreadable_image",
            guidance=GUIDANCE["AMBER_QUALITY"],
            image_issues=[f"The file could not be read as an image ({error}). Retake or re-save it as JPG/PNG."],
            malignant_like_score=None,
            score_reliable=False,
            member_score_range=None,
            thresholds=dict(green_below=round(self.th["t_green"], 4), red_at_or_above=round(self.th["t_red"], 4)),
            oral_image_similarity=None,
            quality=None,
            disclaimer=DISCLAIMER,
        )

    # ------------------------------------------------------------------ explanation
    def save_gradcam(self, image: str | Path | Image.Image, out_path: str | Path, member: int = 0) -> Path:
        """Save original | Grad-CAM overlay side by side (where the model 'looked')."""
        import matplotlib

        img = image if isinstance(image, Image.Image) else load_rgb(image)
        img = img.convert("RGB")
        if max(img.size) > 768:
            img.thumbnail((768, 768), Image.Resampling.BICUBIC)
        cam = self.gradcam(img, member)
        heat = (matplotlib.colormaps["jet"](cam)[..., :3] * 255).astype(np.float32)
        base = np.asarray(img, dtype=np.float32)
        overlay = (0.55 * base + 0.45 * heat).clip(0, 255).astype(np.uint8)
        canvas = Image.new("RGB", (img.width * 2 + 10, img.height), "white")
        canvas.paste(img, (0, 0))
        canvas.paste(Image.fromarray(overlay), (img.width + 10, 0))
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out_path, quality=92)
        return out_path

    def gradcam(self, image: str | Path | Image.Image, member: int = 0) -> np.ndarray:
        """Grad-CAM heat-map (H x W in [0,1], at the image's resolution) for one ensemble member."""
        img = image if isinstance(image, Image.Image) else load_rgb(image)
        net, tf, _ = self.members[member]
        target = _last_conv_block(net)
        store = {}

        def fwd_hook(_m, _i, out):
            store["a"] = out
            out.register_hook(lambda g: store.__setitem__("g", g))

        h = target.register_forward_hook(fwd_hook)
        try:
            x = tf(torch.from_numpy(np.array(img.convert("RGB"))).permute(2, 0, 1)).unsqueeze(0).to(self.device)
            with torch.enable_grad():
                net.zero_grad(set_to_none=True)
                net(x).sum().backward()
            a, g = store["a"].detach().float(), store["g"].detach().float()  # (1, C, h, w)
            w = g.mean(dim=(2, 3), keepdim=True)
            cam = torch.relu((w * a).sum(1, keepdim=True))
            # bicubic: the 7x7 / 12x12 map becomes smooth blobs instead of bilinear "diamonds"
            cam = torch.nn.functional.interpolate(cam, size=img.size[::-1], mode="bicubic", align_corners=False)[0, 0]
            cam = cam.clamp(min=0)
            cam = cam - cam.min()
            cam = cam / (cam.max() + 1e-8)
            return cam.cpu().numpy()
        finally:
            h.remove()
            net.zero_grad(set_to_none=True)


def _last_conv_block(net):
    """Last spatial (N, C, H, W) feature block of the CNNs used here (ConvNeXt, EfficientNet, ResNet)."""
    if hasattr(net, "stages"):      # ConvNeXt
        return net.stages[-1]
    if hasattr(net, "layer4"):      # ResNet
        return net.layer4
    if hasattr(net, "conv_head"):   # EfficientNet family: blocks -> conv_head
        return net.conv_head
    raise ValueError("Grad-CAM is only implemented for CNN members (ConvNeXt / EfficientNet / ResNet)")
