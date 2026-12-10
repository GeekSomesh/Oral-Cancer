"""Adapter for the Sri Lankan oral-cavity photo dataset (Piyarathne et al., Oral Oncology 2024).

Yields (image_path, category, patient_id, clinical_diagnosis) using Imagewise_Data.csv:
  OCA                      -> "oral cancer"   (binary label 1)
  Healthy (normal mucosa)  -> "healthy"       (binary label 0)
  Benign                   -> "benign"        (binary label 0)
  OPMD                     -> "opmd"          (kept out of the binary task)
A few rows whose clinical diagnosis contradicts their category (e.g. "Healthy" with diagnosis OLP,
"Benign" with leukoplakia / lichen planus) are re-assigned to "opmd" so they cannot add label noise.
Patient id = first two parts of the image name (e.g. R-01-03 -> R-01); the split keeps all images
of one patient together.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

# potentially malignant terms (leuk... but not "leukoedema", a normal variant)
_OPMD_TERMS = re.compile(r"leuk(?!o?e?dema)|lich|\bolp\b|erythropl|erythroleuk|\bdle\b|\bolr\b|\bpvl\b|\bosf\b", re.I)


def iter_srilanka(root: Path):
    images = {p.stem: p for p in root.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
    metas = list(root.rglob("Imagewise_Data.csv"))
    if not images or not metas:
        print(f"[srilanka] images or Imagewise_Data.csv not found under {root} - skipped")
        return
    with open(metas[0], newline="", encoding="utf-8", errors="replace") as fh:
        for row in csv.DictReader(fh):
            name = row["Image Name"].strip()
            p = images.get(name)
            if p is None:
                continue
            cat = row["Category"].strip().lower()
            dx = (row.get("Clinical Diagnosis") or "").strip()
            if cat == "oca":
                category = "oral cancer"
            elif cat == "healthy":
                category = "healthy" if dx.lower().startswith("normal") else "opmd"
            elif cat == "benign":
                category = "opmd" if _OPMD_TERMS.search(dx) else "benign"
            elif cat == "opmd":
                category = "opmd"
            else:
                continue
            yield p, category, "-".join(name.split("-")[:2]), dx
