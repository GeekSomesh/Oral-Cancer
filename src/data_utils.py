"""Image loading, dataset scanning and duplicate / near-duplicate detection utilities.

The two Kaggle datasets overlap heavily (zaidpy re-publishes the shivam images under new
names, and its v1/v2 folders share most files, sometimes as crops, zooms or colour-edited
copies). If those copies end up on both sides of a train/test split, test scores become
meaningless, so every split in this project is built on *duplicate groups*, not files.

A duplicate group is the connected component of the graph whose edges are:
  1. identical bytes (MD5),
  2. perceptual-hash match under any of the 8 rotations/flips (Hamming <= PHASH_SURE_DIST, or
     <= PHASH_MAX_DIST when the DINOv2 embeddings agree too: cosine >= PHASH_CONFIRM_SIM),
  3. DINOv2-embedding neighbours (cosine >= EMB_CANDIDATE_SIM) that are *confirmed* by
     geometric SIFT keypoint matching (>= SIFT_MIN_INLIERS RANSAC inliers), or are almost
     identical in embedding space (cosine >= EMB_AUTO_SIM).
"""
from __future__ import annotations

import hashlib
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from config import CATEGORY_LABEL, IMG_EXTS, SOURCES

warnings.filterwarnings("ignore", message="Palette images with Transparency")

PHASH_MAX_DIST = 8          # of 64 bits
PHASH_SURE_DIST = 2         # pHash matches above this distance must also be embedding-similar
PHASH_CONFIRM_SIM = 0.85    # (a distance-8 match between two different photos was found in the EDA)
COPY_CONFIRM_SIM = 0.95     # stricter confirmation between look-alike files (see build_duplicate_groups)
EMB_AUTO_SIM = 0.96        # cosine similarity treated as duplicate without further checks
EMB_CANDIDATE_SIM = 0.86    # pairs above this are checked with SIFT
SIFT_MIN_INLIERS = 20       # RANSAC-consistent keypoint matches needed to call a pair a copy
KNN_CANDIDATES = 15         # embedding neighbours per image that are SIFT-checked


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------
def load_rgb(path: str | Path, max_side: int | None = None, allow_truncated: bool = False) -> Image.Image:
    """Open any common image format as an RGB PIL image.

    Handles EXIF orientation, palette/alpha images (composited on white), 16-bit / CMYK /
    grayscale inputs, multi-frame files (first frame) and WEBP/AVIF content saved with a
    misleading ".jpeg" extension (several files in the zaidpy dataset are like that).
    Incomplete (truncated) files raise OSError unless allow_truncated=True (missing part -> grey).
    """
    if allow_truncated:
        from PIL import ImageFile

        prev = ImageFile.LOAD_TRUNCATED_IMAGES
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        try:
            return load_rgb(path, max_side)
        finally:
            ImageFile.LOAD_TRUNCATED_IMAGES = prev
    im = Image.open(path)
    try:
        im.seek(0)
    except EOFError:
        pass
    if max_side is not None and im.format in ("JPEG", "MPO") and max(im.size) > max_side:
        # fast reduced-scale JPEG decoding; draft never goes below the requested size
        s = max_side / max(im.size)
        im.draft("RGB", (max(1, int(im.size[0] * s)), max(1, int(im.size[1] * s))))
    im = ImageOps.exif_transpose(im)
    if im.mode in ("P", "PA", "LA", "RGBA") or "transparency" in im.info:
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    if im.mode == "I;16" or im.mode == "I":
        arr = np.asarray(im, dtype=np.float32)
        arr = 255 * (arr - arr.min()) / max(1.0, float(arr.max() - arr.min()))
        im = Image.fromarray(arr.astype(np.uint8))
    im = im.convert("RGB")
    if max_side is not None and max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.Resampling.BICUBIC)
    return im


def md5_file(path: str | Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def _category_label(category: str):
    key = category.strip().lower()
    if key not in CATEGORY_LABEL:
        raise ValueError(f"Unknown category '{category}' - add it to config.CATEGORY_LABEL")
    return CATEGORY_LABEL[key]


def list_folders(root: Path):
    """kind='folders': yields (path, category, patient_id, diagnosis); category = sub-folder name."""
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for p in sorted(class_dir.iterdir()):
            if p.suffix.lower() in IMG_EXTS:
                yield p, class_dir.name, None, None


def list_coco(root: Path):
    """kind='coco' (PhotoMOCI): image-level category = the category of its lesion annotation(s)."""
    import json

    by_name = {}
    for p in root.rglob("*"):
        if p.suffix.lower() in IMG_EXTS:
            by_name.setdefault(p.name, p)
    seen = set()
    for js in sorted(root.rglob("*.json")):
        coco = json.loads(js.read_text(encoding="utf-8"))
        if not isinstance(coco, dict) or "images" not in coco or "annotations" not in coco:
            continue
        cats = {c["id"]: c["name"] for c in coco.get("categories", [])}
        img_cats = {}
        for a in coco["annotations"]:
            img_cats.setdefault(a["image_id"], set()).add(cats.get(a["category_id"], str(a["category_id"])))
        for im in coco["images"]:
            name = Path(im["file_name"]).name
            p = by_name.get(name)
            c = img_cats.get(im["id"], set())
            if p is None or len(c) != 1 or p in seen:
                continue
            seen.add(p)
            # PhotoMOCI file names often start with the capture date ("11-04-2008 015.jpg"):
            # photos from the same day are treated as one (possible) patient session for splitting
            m = re.match(r"^(\d{1,2}-\d{1,2}(?:-\d{2,4})?)[ _]", p.name)
            cat = next(iter(c))
            yield p, cat, (m.group(1) if m else None), cat


def list_srilanka(root: Path):
    """kind='srilanka': categories and patient ids from the dataset's Imagewise_Data.csv."""
    from srilanka import iter_srilanka  # small adapter module next to this file

    yield from iter_srilanka(root)


LISTERS = {"folders": list_folders, "coco": list_coco, "srilanka": list_srilanka}


def scan_sources(project_root: Path, only: list[str] | None = None) -> pd.DataFrame:
    """One row per raw image file of every available source, with basic file metadata."""
    rows = []
    for source, spec in SOURCES.items():
        if only is not None and source not in only:
            continue
        if not spec["root"].exists():
            print(f"[scan] source '{source}' not found at {spec['root']} - skipped")
            continue
        for p, category, patient, diagnosis in LISTERS[spec["kind"]](spec["root"]):
            with Image.open(p) as im:
                fmt, mode, (w, h) = im.format, im.mode, im.size
                n_frames = getattr(im, "n_frames", 1)
                exif_orient = im.getexif().get(0x0112, 1)
            if exif_orient in (5, 6, 7, 8):
                w, h = h, w  # report the size the image is displayed at
            rows.append(dict(
                rel_path=p.relative_to(project_root).as_posix(),
                source=source,
                category=str(category).strip().lower(),
                label=_category_label(category),
                patient_id=patient,
                diagnosis=diagnosis,
                file_name=p.name,
                extension=p.suffix.lower(),
                true_format=fmt,
                mode=mode,
                width=w,
                height=h,
                n_frames=n_frames,
                exif_rotated=exif_orient not in (None, 1),
                file_kb=p.stat().st_size / 1024,
                md5=md5_file(p),
            ))
    df = pd.DataFrame(rows)
    df["label"] = df["label"].astype("float")  # NaN = outside the binary task (OPMD)
    df["megapixels"] = df.width * df.height / 1e6
    df["aspect_ratio"] = df.width / df.height
    return df


# --------------------------------------------------------------------------------------
# Perceptual hashing (rotation / flip invariant)
# --------------------------------------------------------------------------------------
def _phash_bits(img: Image.Image, hash_size: int = 8, highfreq: int = 4) -> np.ndarray:
    """Standard DCT perceptual hash -> 64 bits (same algorithm as imagehash.phash)."""
    from scipy.fftpack import dct

    n = hash_size * highfreq
    g = np.asarray(img.convert("L").resize((n, n), Image.Resampling.LANCZOS), dtype=np.float64)
    d = dct(dct(g, axis=0, norm=None), axis=1, norm=None)[:hash_size, :hash_size]
    return (d > np.median(d)).flatten().astype(np.uint8)


def dihedral_phash_bits(img: Image.Image) -> np.ndarray:
    """pHash bits of the 8 rotations/flips of an image -> (8, 64) uint8; row 0 = original."""
    out = []
    for k in range(4):
        r = img.rotate(90 * k, expand=True)
        out.append(_phash_bits(r))
        out.append(_phash_bits(ImageOps.mirror(r)))
    return np.stack(out)


def dihedral_hamming_matrix(bits: np.ndarray) -> np.ndarray:
    """bits: (N, 8, 64). Returns (N, N) minimum Hamming distance over the 8 transforms."""
    base = bits[:, 0, :].astype(np.float32)  # float32 matmul uses BLAS; 0/1 sums <= 64 are exact
    n = len(bits)
    dist = np.full((n, n), 64, dtype=np.float32)
    for k in range(8):
        v = bits[:, k, :].astype(np.float32)
        d = base @ (1 - v).T + (1 - base) @ v.T
        np.minimum(dist, d, out=dist)
    dist = np.minimum(dist, dist.T)
    np.fill_diagonal(dist, 0)
    return np.rint(dist).astype(np.int16)


# --------------------------------------------------------------------------------------
# SIFT geometric verification
# --------------------------------------------------------------------------------------
def sift_features(img: Image.Image, max_side: int = 512, n_features: int = 800):
    import cv2

    im = img.copy()
    im.thumbnail((max_side, max_side))
    g = cv2.equalizeHist(cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY))
    sift = cv2.SIFT_create(nfeatures=n_features)
    kp, des = sift.detectAndCompute(g, None)
    pts = np.float32([k.pt for k in kp]) if kp else np.zeros((0, 2), np.float32)
    if des is not None:
        des = np.clip(np.rint(des), 0, 255).astype(np.uint8)  # SIFT descriptors are integer-valued, 4x smaller
    return pts, des


def sift_inliers(fa, fb, ratio: float = 0.75) -> int:
    """Number of RANSAC homography inliers between two images' SIFT features."""
    import cv2

    (pa, da), (pb, db) = fa, fb
    if da is None or db is None or len(da) < 8 or len(db) < 8:
        return 0
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da.astype(np.float32), db.astype(np.float32), k=2)
    good = [m for m, n in (x for x in matches if len(x) == 2) if m.distance < ratio * n.distance]
    if len(good) < 8:
        return 0
    src = pa[[m.queryIdx for m in good]]
    dst = pb[[m.trainIdx for m in good]]
    _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 8.0)
    return int(mask.sum()) if mask is not None else 0


# --------------------------------------------------------------------------------------
# Grouping
# --------------------------------------------------------------------------------------
class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, a: int) -> int:
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def build_duplicate_groups(md5: list[str], phash_dist: np.ndarray, emb: np.ndarray,
                           sift_feats: list | None = None, shot_key: list | None = None, verbose: bool = True):
    """Return (group_id array, edges DataFrame) linking copies of the same photograph.

    shot_key: optional per-file key (e.g. "source|patient_id", or the source name for a clinical set with
    uniform framing); files sharing a key look alike without being copies (shots of one mouth, or standardized
    clinic photos). Between them only copy-level evidence counts as a duplicate: identical bytes, or a
    perceptual-hash distance <= PHASH_SURE_DIST together with an embedding cosine >= COPY_CONFIRM_SIM.
    """
    n = len(md5)
    uf = UnionFind(n)
    edges = []
    key = None if shot_key is None else np.array([k if k else f"__file{i}" for i, k in enumerate(shot_key)], dtype=object)
    same_shot = (lambda a, b: False) if key is None else (lambda a, b: key[a] == key[b])
    n_kept_apart = 0
    # 1. identical bytes
    first = {}
    for i, h in enumerate(md5):
        if h in first:
            uf.union(first[h], i)
            edges.append((first[h], i, "md5", np.nan, 0))
        else:
            first[h] = i
    sim = emb @ emb.T
    np.fill_diagonal(sim, -1)
    # 2. perceptual hash (rotation/flip invariant); loose matches need embedding confirmation
    ii, jj = np.where(np.triu(phash_dist <= PHASH_MAX_DIST, 1))
    for a, b in zip(ii, jj):
        if phash_dist[a, b] > PHASH_SURE_DIST and sim[a, b] < PHASH_CONFIRM_SIM:
            continue
        if same_shot(a, b) and (phash_dist[a, b] > PHASH_SURE_DIST or sim[a, b] < COPY_CONFIRM_SIM):
            n_kept_apart += 1
            continue
        uf.union(a, b)
        edges.append((a, b, "phash", float(sim[a, b]), int(phash_dist[a, b])))
    # 3. embedding neighbours (+ SIFT confirmation)
    checked = set()
    nn = np.argsort(-sim, axis=1)[:, :KNN_CANDIDATES]
    for a in range(n):
        for b in nn[a]:
            s = sim[a, b]
            if s < EMB_CANDIDATE_SIM:
                break
            pair = (min(a, b), max(a, b))
            if pair in checked:
                continue
            checked.add(pair)
            if uf.find(a) == uf.find(b):
                continue
            if same_shot(a, b):
                n_kept_apart += 1
                continue
            if s >= EMB_AUTO_SIM:
                uf.union(a, b)
                edges.append((pair[0], pair[1], "embedding", float(s), -1))
            elif sift_feats is not None:
                inl = sift_inliers(sift_feats[a], sift_feats[b])
                if inl >= SIFT_MIN_INLIERS:
                    uf.union(a, b)
                    edges.append((pair[0], pair[1], "sift", float(s), inl))
    groups = np.array([uf.find(i) for i in range(n)])
    # relabel to 0..G-1
    _, groups = np.unique(groups, return_inverse=True)
    edges = pd.DataFrame(edges, columns=["i", "j", "method", "emb_sim", "detail"])
    if verbose:
        print(f"{n} files -> {groups.max() + 1} duplicate groups; edges by method:",
              edges.method.value_counts().to_dict(),
              f"| look-alike pairs (same patient, or standardized clinical set) kept as separate photos: {n_kept_apart}")
    return groups, edges
