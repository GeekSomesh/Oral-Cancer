"""Oral-cancer photo triage: RGB image -> RED / AMBER / GREEN + required response.

Usage (from the project folder):
    .venv\\Scripts\\python predict.py path\\to\\photo.jpg
    .venv\\Scripts\\python predict.py path\\to\\folder_of_photos --json results.json
    .venv\\Scripts\\python predict.py photo.jpg --cam             # also save a Grad-CAM heat-map

Research prototype - not a medical device. See README.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from config import IMG_EXTS, REPORTS_DIR  # noqa: E402

COLORS = {"RED": "\033[41m\033[97m", "AMBER": "\033[43m\033[30m", "GREEN": "\033[42m\033[30m"}
RESET = "\033[0m"


def print_report(path: Path, r: dict, color: bool = True) -> None:
    ind = r["indicator"]
    tag = f"{COLORS[ind]}  {ind}  {RESET}" if color else f"[{ind}]"
    print("=" * 78)
    print(f"Image            : {path}")
    print(f"Indicator        : {tag}")
    print(f"Research meaning : {r['research_meaning']}")
    print(f"Required response: {r['required_response']}")
    if r["image_issues"]:
        print("Why AMBER        :")
        for s in r["image_issues"]:
            print(f"   - {s}")
    score_note = "" if r["score_reliable"] else "   (not reliable for this image - see above)"
    print(f"Model score      : {r['malignant_like_score']:.3f}  "
          f"[GREEN < {r['thresholds']['green_below']:.3f} <= AMBER < {r['thresholds']['red_at_or_above']:.3f} <= RED]"
          + score_note)
    print("What to do next  :")
    for g in r["guidance"]:
        print(f"   * {g}")
    print(f"Note             : {r['disclaimer']}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Oral cancer RGB-photo triage (RED / AMBER / GREEN)")
    ap.add_argument("inputs", nargs="+", help="image files and/or folders")
    ap.add_argument("--json", type=str, default=None, help="write all results to this JSON file")
    ap.add_argument("--cam", action="store_true", help="save Grad-CAM heat-maps to reports/gradcam/")
    ap.add_argument("--cpu", action="store_true", help="force CPU inference")
    ap.add_argument("--no-color", action="store_true")
    args = ap.parse_args()

    paths: list[Path] = []
    for s in args.inputs:
        p = Path(s)
        if p.is_dir():
            paths += sorted(q for q in p.rglob("*") if q.suffix.lower() in IMG_EXTS)
        elif p.exists():
            paths.append(p)
        else:
            print(f"Not found: {p}", file=sys.stderr)
    if not paths:
        sys.exit("No images to process.")

    from triage import OralCancerTriage  # heavy import after argument parsing

    engine = OralCancerTriage(device="cpu" if args.cpu else None)
    results = {}
    for p in paths:
        try:
            r = engine.predict(p)
        except Exception as e:  # unreadable / corrupt file -> AMBER (recapture)
            r = engine.unreadable_result(str(e))
        results[str(p)] = r
        print_report(p, r, color=not args.no_color)
        if args.cam and r["score_reliable"]:
            out = REPORTS_DIR / "gradcam" / f"{p.stem}_gradcam.jpg"
            engine.save_gradcam(p, out)
            print(f"Grad-CAM         : {out}")
    print("=" * 78)
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2))
        print(f"Saved {len(results)} result(s) to {args.json}")


if __name__ == "__main__":
    main()
