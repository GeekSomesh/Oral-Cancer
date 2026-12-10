"""Build a clean, de-duplicated, leak-free dataset from all downloaded image sources.

Outputs (data/processed/, <tag> is empty for the main dataset):
  files_manifest<tag>.csv   one row per raw file: metadata, quality metrics, duplicate group
  duplicate_edges<tag>.csv  every duplicate link found and by which method
  dataset<tag>.csv          one row per unique, label-consistent photograph of the binary task
                            (cancer / non-cancer) with split ("dev"/"test") and CV fold (0-4, -1 = test)
  opmd<tag>.csv             unique photographs of oral potentially malignant disorders (kept out of
                            training; used only for an exploratory analysis)
  cache/dinov2_files<tag>.npy  DINOv2 embeddings of every raw file (row-aligned with the manifest)
  cache/img448/<uid>.jpg    resized copy of every unique photograph (short side <= 448 px)

Run from the project root:
  .venv\\Scripts\\python -I src\\prepare_data.py                         (all available sources)
  .venv\\Scripts\\python -I src\\prepare_data.py --sources zaidpy_v1 zaidpy_v2 shivam --tag _orig
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

from config import CACHE_DIR, DATA_PROCESSED, PROJECT_ROOT, SEED, SOURCES
from data_utils import (UnionFind, build_duplicate_groups, dihedral_hamming_matrix,
                        dihedral_phash_bits, load_rgb, scan_sources, sift_features)
from embeddings import embed_images, load_dinov2
from quality import quality_metrics

CACHE_SHORT_SIDE = 448
CACHE_DECODE_MAX = 1536  # large JPEGs are decoded at reduced scale (>= this long side) before resizing
N_THREADS = 8            # image decoding, OpenCV and numpy release the GIL
DINO_INPUT = 224         # embeddings.embed_images squashes every image to 224 x 224
SPLIT_LINK_SIM = 0.93      # near-identical (but not duplicate) photos are kept in the same split
TEST_FRACTION = 0.20
N_FOLDS = 5
# diagnoses assigned by clinicians (the web sets re-publish some of these photos with their own labels)
CLINICAL_SOURCES = ("chandrashekar", "photomoci", "srilanka")
# clinical sets with uniform framing: different patients' photos look alike, so within these sets only
# copy-level evidence counts as a duplicate and patient / session ids (not similarity) group the split
STANDARDIZED_SOURCES = ("srilanka", "photomoci")
# which copy represents a photograph: clinical original first, then the largest image, then this order
SOURCE_PRIORITY = {"chandrashekar": 0, "photomoci": 1, "srilanka": 2, "shivam": 3, "zaidpy_v1": 4, "zaidpy_v2": 5}


def _file_features(path: Path):
    """Per-file features for de-duplication and the quality report. Returns ((q, bits, sift, dino_img), None)
    or (None, error) for files that cannot be decoded completely (truncated / corrupted)."""
    try:
        img = load_rgb(path, max_side=1024)  # every feature below works at <= 512 px
    except (OSError, SyntaxError, ValueError) as e:
        return None, f"{type(e).__name__}: {e}"
    q = quality_metrics(img)                 # (works on a <= 512 px copy internally)
    small = img.copy()
    small.thumbnail((512, 512), Image.Resampling.BICUBIC)
    dino_img = small.resize((DINO_INPUT, DINO_INPUT), Image.Resampling.BICUBIC)  # what embed_images would do
    return (q, dihedral_phash_bits(small), sift_features(small), dino_img), None


def _cache_image(job):
    src, out = job
    if out.exists():
        return
    img = load_rgb(src, max_side=CACHE_DECODE_MAX)
    w, h = img.size
    s = CACHE_SHORT_SIDE / min(w, h)
    if s < 1:
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.Resampling.BICUBIC)
    img.save(out, quality=95)


def main(sources: list[str] | None = None, tag: str = ""):
    t0 = time.time()
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    (CACHE_DIR / "img448").mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- scan + per-file features
    files = scan_sources(PROJECT_ROOT, only=sources)
    print(f"Scanned {len(files)} files in {time.time() - t0:.1f}s")
    print(files.groupby(["source", "category"]).size())

    feat_cache = CACHE_DIR / f"features{tag}.pkl"
    key = list(zip(files.rel_path, files.md5))
    cached = pd.read_pickle(feat_cache) if feat_cache.exists() else None
    if cached is not None and cached["key"] == key:
        print(f"Using cached per-file features ({feat_cache.name})")
        ok, bad, qrows, bits, sifts, emb = (cached[k] for k in ("ok", "bad", "qrows", "bits", "sifts", "emb"))
        del cached
    else:
        with ThreadPoolExecutor(N_THREADS) as ex:
            results = list(tqdm(ex.map(_file_features, [PROJECT_ROOT / p for p in files.rel_path]),
                                total=len(files), desc="hash/quality/SIFT", mininterval=10))
        ok = [res is not None for res, _ in results]
        bad = [(p, err) for p, (res, err) in zip(files.rel_path, results) if res is None]
        results = [res for res, _ in results if res is not None]
        qrows, bits, sifts, thumbs = (list(x) for x in zip(*results))
        del results
        print("Computing DINOv2 embeddings ...")
        emb = embed_images(thumbs, load_dinov2("cuda"))
        del thumbs
        pd.to_pickle(dict(key=key, ok=ok, bad=bad, qrows=qrows, bits=bits, sifts=sifts, emb=emb), feat_cache)
    pd.DataFrame(bad, columns=["rel_path", "error"]).to_csv(DATA_PROCESSED / f"excluded_files{tag}.csv", index=False)
    if bad:
        print(f"Excluded {len(bad)} unreadable / corrupted file(s):")
        for p, err in bad:
            print(f"   {p}: {err}")
    files = files[ok].reset_index(drop=True)
    q = pd.DataFrame(qrows).drop(columns=["width", "height", "min_side"])
    files = pd.concat([files, q], axis=1)
    files["min_side"] = files[["width", "height"]].min(axis=1)  # of the ORIGINAL image
    np.save(CACHE_DIR / f"dinov2_files{tag}.npy", emb)

    # ---------------------------------------------------------------- duplicate groups
    pd_mat = dihedral_hamming_matrix(np.stack(bits))
    # files sharing a key need copy-level evidence to count as duplicates (see build_duplicate_groups):
    # all files of a standardized clinical set share one key; elsewhere shots of one patient / session do
    strict_key = [s if s in STANDARDIZED_SOURCES else (f"{s}|{p}" if isinstance(p, str) and p else "")
                  for s, p in zip(files.source, files.patient_id)]
    groups, edges = build_duplicate_groups(files.md5.tolist(), pd_mat, emb, sifts, shot_key=strict_key)
    files["dup_group"] = groups
    for c in ("i", "j"):
        edges[c + "_path"] = files.rel_path.values[edges[c].values]
    edges.to_csv(DATA_PROCESSED / f"duplicate_edges{tag}.csv", index=False)

    g = files.groupby("dup_group")
    files["group_size"] = g.rel_path.transform("size")
    files["group_sources"] = g.source.transform(lambda s: "+".join(sorted(set(s))))

    # one label per photograph: if a clinical source publishes the photograph, the clinicians' label counts
    # (web re-uploads are second-hand); any remaining disagreement -> label unknown -> photograph removed
    lab3 = files.label.fillna(-1)  # -1 = OPMD
    clinical = files.source.isin(CLINICAL_SOURCES)
    has_clinical = clinical.groupby(files.dup_group).transform("any")
    authoritative = clinical | ~has_clinical
    auth_lab = lab3.where(authoritative)
    files["label_conflict"] = auth_lab.groupby(files.dup_group).transform("nunique") > 1
    resolved = auth_lab.groupby(files.dup_group).transform("first")
    files["web_label_corrected"] = ~authoritative & (lab3 != resolved) & ~files.label_conflict

    # representative = clinical original first, then the largest image, then preferred source
    files["_tier"] = (~clinical).astype(int)
    files["_prio"] = files.source.map(SOURCE_PRIORITY)
    files["_px"] = files.width * files.height
    rep_idx = (files.sort_values(["dup_group", "_tier", "_px", "_prio"], ascending=[True, True, False, True])
               .groupby("dup_group").head(1).index)
    files["is_representative"] = False
    files.loc[rep_idx, "is_representative"] = True
    files = files.drop(columns=["_tier", "_prio", "_px"])

    uniq = files[files.is_representative & ~files.label_conflict].copy().reset_index()
    uniq = uniq.rename(columns={"index": "file_row"})
    uniq["uid"] = "img_" + uniq.md5.str[:12]
    n_conf = files.loc[files.label_conflict, "dup_group"].nunique()
    corr = files[files.web_label_corrected]
    print(f"Unique photographs: {files.dup_group.nunique()} | label-conflict groups removed: {n_conf}")
    print(f"Web copies whose label disagreed with the clinical source (clinical label used): {len(corr)} files, "
          f"{corr.dup_group.nunique()} photographs")
    if len(corr):
        print(corr.groupby(["source", "category"]).size().rename("files"))

    # ---------------------------------------------------------------- split groups
    # duplicates are already merged; additionally keep together
    # (a) photos of the same patient / session (the ids of every copy of a photograph count), and
    # (b) near-identical photos (DINOv2 cosine >= SPLIT_LINK_SIM) - except between two photos of the same
    #     source that both carry patient ids: there the ids decide (similar framing != same patient)
    e = emb[uniq.file_row.values]
    sim = e @ e.T
    np.fill_diagonal(sim, -1)
    uf = UnionFind(len(uniq))
    has_id, src = uniq.patient_id.notna().values, uniq.source.values
    for a, b in zip(*np.where(np.triu(sim >= SPLIT_LINK_SIM, 1))):
        if not (has_id[a] and has_id[b] and src[a] == src[b]):
            uf.union(a, b)
    with_id = files[files.patient_id.notna()]
    keys_of_group = (with_id.source + "|" + with_id.patient_id.astype(str)).groupby(with_id.dup_group).agg(set)
    owner = {}
    for i, grp in enumerate(uniq.dup_group.values):
        for k in keys_of_group.get(grp, ()):
            if k in owner:
                uf.union(owner[k], i)
            else:
                owner[k] = i
    uniq["split_group"] = [uf.find(i) for i in range(len(uniq))]
    sizes = uniq.split_group.value_counts()
    print(f"Split groups: {len(sizes)} | largest: {sizes.head(5).tolist()}")

    # ---------------------------------------------------------------- split (binary task only)
    ds = uniq[uniq.label.notna()].copy().reset_index(drop=True)
    ds["label"] = ds.label.astype(int)
    ds["strat"] = ds.label.astype(str) + "_" + ds.source
    sgkf = StratifiedGroupKFold(n_splits=int(round(1 / TEST_FRACTION)), shuffle=True, random_state=SEED)
    # of the 5 group-disjoint candidate test folds, take the one whose class x source counts are closest to
    # TEST_FRACTION of every stratum (chi-square distance; decided on labels only, before any training)
    expected = ds.strat.value_counts() * TEST_FRACTION
    best = None
    for cand_dev, cand_test in sgkf.split(ds, ds.strat, ds.split_group):
        got = ds.strat.iloc[cand_test].value_counts().reindex(expected.index, fill_value=0)
        dist = float((((got - expected) ** 2) / expected).sum())
        if best is None or dist < best[0]:
            best = (dist, cand_dev, cand_test)
    dist, dev_idx, test_idx = best
    print(f"Test fold chosen by class x source balance (chi-square distance {dist:.1f})")
    ds["split"] = "dev"
    ds.loc[test_idx, "split"] = "test"
    ds["fold"] = -1
    dev = ds[ds.split == "dev"]
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for k, (_, va) in enumerate(sgkf.split(dev, dev.strat, dev.split_group)):
        ds.loc[dev.index[va], "fold"] = k
    opmd = uniq[uniq.label.isna()].copy()

    # ---------------------------------------------------------------- image cache for training
    for frame in (ds, opmd):
        jobs = [(PROJECT_ROOT / r, CACHE_DIR / "img448" / f"{u}.jpg") for r, u in zip(frame.rel_path, frame.uid)]
        with ThreadPoolExecutor(N_THREADS) as ex:
            list(tqdm(ex.map(_cache_image, jobs), total=len(jobs), desc="cache", mininterval=10))
        frame["cache_path"] = [f"data/processed/cache/img448/{u}.jpg" for u in frame.uid]

    files.to_csv(DATA_PROCESSED / f"files_manifest{tag}.csv", index=False)
    keep = ["uid", "rel_path", "cache_path", "label", "category", "source", "patient_id", "group_sources",
            "group_size", "dup_group", "split_group", "split", "fold", "width", "height", "true_format",
            "file_row", "min_side"] + [c for c in q.columns]
    ds[keep].to_csv(DATA_PROCESSED / f"dataset{tag}.csv", index=False)
    opmd[[c for c in keep if c not in ("split", "fold")]].to_csv(DATA_PROCESSED / f"opmd{tag}.csv", index=False)

    print("\nFinal binary dataset:")
    print(pd.crosstab([ds.split, ds.fold], ds.label, margins=True))
    print(pd.crosstab(ds.source, [ds.split, ds.label]))
    print(f"OPMD photographs kept aside: {len(opmd)}")
    print(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="*", default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    main(a.sources, a.tag)
