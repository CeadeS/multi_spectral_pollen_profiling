#!/usr/bin/env python3
"""
Create a metadata table for all images in a ZIP archive that have no annotation,
e.g. complete honey sample measurements that should be classified.

The archive is expected to contain <measurement>/<image>.tif (any depth); the first
path component is used as "folder", so results can be aggregated per measurement.
Labels are set to 0 as a placeholder; use scripts/evaluate.py with --unlabeled.

Usage:
    python scripts/make_unlabeled_metadata.py data/samples.zip data/metadata/samples.pkl
"""
import argparse
import zipfile
from pathlib import Path

import pandas as pd


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zip", help="image archive")
    ap.add_argument("out", help="output .pkl (a .csv copy is written next to it)")
    args = ap.parse_args()

    with zipfile.ZipFile(args.zip) as zf:
        names = sorted(n for n in zf.namelist() if n.lower().endswith((".tif", ".tiff")))
    if not names:
        raise SystemExit(f"No TIFF files in {args.zip}")
    df = pd.DataFrame({
        "filename": names,
        "label": 0,
        "class_name": "",
        "folder": [n.split("/")[-2] if "/" in n else "" for n in names],
    })
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(out)
    df.to_csv(out.with_suffix(".csv"), index=False)
    print(f"Wrote {out}: {len(df)} images in {df['folder'].nunique()} folders")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
