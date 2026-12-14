#!/usr/bin/env python3
"""
Collect prediction files of several models into one accuracy table.

Usage:
    python scripts/summarize.py runs/*/test_predictions.csv --out runs/summary.csv

Writes <out> (one row per model: overall and per-class accuracy) and
<out stem>_per_folder.csv (accuracy per model and measurement).
Beads and non-pollen particles are excluded unless --all-classes is given.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from classify.pollen_classes import NON_TARGET_CLASSES  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("predictions", nargs="+", help="<run>/<name>_predictions.csv files")
    ap.add_argument("--out", default="runs/summary.csv")
    ap.add_argument("--all-classes", action="store_true")
    args = ap.parse_args()

    rows, per_folder = [], []
    for f in args.predictions:
        df = pd.read_csv(f)
        if "correct" not in df.columns:
            print(f"skip {f}: no ground truth")
            continue
        if not args.all_classes:
            df = df[~df["class_name"].isin(NON_TARGET_CLASSES)]
        model = Path(f).parent.name
        row = {"model": model, "n": len(df), "accuracy": df["correct"].mean() * 100}
        row.update({f"acc_{c}": v * 100 for c, v in df.groupby("class_name")["correct"].mean().items()})
        rows.append(row)
        pf = df.groupby(["folder", "class_name"])["correct"].agg(["mean", "size"]).reset_index()
        pf.insert(0, "model", model)
        per_folder.append(pf.rename(columns={"mean": "accuracy", "size": "n"}))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(out, index=False)
    if per_folder:
        pd.concat(per_folder).to_csv(out.with_name(out.stem + "_per_folder.csv"), index=False)
    print(summary.round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
