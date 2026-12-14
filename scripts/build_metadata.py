#!/usr/bin/env python3
"""
Build the training and test metadata tables for every model from the annotation workbook.

The workbook has one sheet per model ("Model 1" ... "Model 6", "final Model"). Each sheet
lists the measurements (.cif files) used for that model, one per row, with the columns

    files          name of the .cif file (with or without the .cif suffix)
    class          class of all particles in that file (see classify/pollen_classes.py)
    number pollen  optional: use only the first N images of that file (0 / empty = all)

A row whose first cell is "Classification" separates the training block (above) from the
test block (below). Training files are looked up in ims/Training/<file>/, test files in
ims/Classification/<file>/.

For every sheet this writes, into --out:

    <Model>_training.csv / .pkl          rows for training (95 %) and validation (5 %)
    <Model>_classification.csv / .pkl    rows for the test set

with the columns  filename (path inside all_images.zip), label, class_name, folder.

Usage:
    python scripts/build_metadata.py --excel annotations.xlsx --ims-root ims --out data/metadata
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import List, Tuple

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from classify.pollen_classes import CLASS_TO_INDEX  # noqa: E402

SHEETS = [
    ("final Model", "final_Model"),
    ("Model 1", "Model_1"),
    ("Model 2", "Model_2"),
    ("Model 3", "Model_3"),
    ("Model 4", "Model_4"),
    ("Model 5", "Model_5"),
    ("Model 6", "Model_6"),
]
COLUMNS = ["filename", "label", "class_name", "folder"]


def normalize_whitespace(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def split_blocks(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split a sheet into the training block and the classification (test) block."""
    first_col = df.columns[0]
    idx = df.index[df[first_col] == "Classification"].tolist()
    if not idx:
        return df.copy(), pd.DataFrame()
    return df.iloc[: idx[0]].copy(), df.iloc[idx[0] + 1:].copy()


def extract_files(df: pd.DataFrame) -> List[Tuple[str, str, int]]:
    """Return (file name without .cif, class name, number of images to use) per row."""
    files_col = "files" if "files" in df.columns else next((c for c in df.columns if "file" in str(c).lower()), None)
    class_col = "class" if "class" in df.columns else next((c for c in df.columns if "class" in str(c).lower()), None)
    num_col = "number pollen" if "number pollen" in df.columns else next(
        (c for c in df.columns if "number" in str(c).lower() and "pollen" in str(c).lower()), None)
    if files_col is None:
        return []
    rows = []
    for _, row in df.iterrows():
        f = str(row.get(files_col, "")).strip()
        if not f or f.lower() in {"nan", "files"}:
            continue
        name = normalize_whitespace(f)
        if name.lower().endswith(".cif"):
            name = name[:-4]
        cls = str(row.get(class_col, "")).strip() if class_col else ""
        num = int(row.get(num_col, 0)) if num_col and pd.notna(row.get(num_col)) else 0
        rows.append((name, cls, num))
    return rows


def class_from_folder(folder: str) -> str | None:
    low = folder.lower()
    for c in CLASS_TO_INDEX:
        if c.replace(" ", "_").lower() in low:
            return c
    return None


def collect_rows(entries, split: str, ims_root: Path, missing: list) -> list:
    rows = []
    for name, cls, num_pollen in entries:
        folder = ims_root / split / name
        if not folder.is_dir():
            missing.append(f"{split}/{name}")
            continue
        cls = cls if cls in CLASS_TO_INDEX else class_from_folder(name)
        if cls is None:
            print(f"[build] Warning: no known class for {name}; skipped")
            continue
        images = sorted(folder.glob("*.tif")) or sorted(folder.glob("*/*.tif"))
        if num_pollen > 0:
            images = images[:num_pollen]
        for img in images:
            rows.append([f"{split}/{name}/{img.name}", CLASS_TO_INDEX[cls], cls, name])
    return rows


def write_table(rows: list, path: Path) -> None:
    df = pd.DataFrame(rows, columns=COLUMNS)
    df.to_csv(path.with_suffix(".csv"), index=False)
    df.to_pickle(path.with_suffix(".pkl"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--excel", required=True, help="annotation workbook (.xlsx)")
    ap.add_argument("--ims-root", default="ims", help="folder with Training/ and Classification/")
    ap.add_argument("--out", default="data/metadata")
    ap.add_argument("--models", default="", help="comma-separated sheet names (default: all)")
    args = ap.parse_args()

    ims_root, out_dir = Path(args.ims_root), Path(args.out)
    for split in ("Training", "Classification"):
        if not (ims_root / split).is_dir():
            print(f"[build] ERROR: missing {ims_root / split}")
            return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    xl = pd.ExcelFile(args.excel)
    chosen = [s.strip() for s in args.models.split(",") if s.strip()] or [name for name, _ in SHEETS]
    for sheet in chosen:
        if sheet not in xl.sheet_names:
            print(f"[build] Skip missing sheet: {sheet}")
            continue
        stem = dict(SHEETS).get(sheet, sheet.replace(" ", "_"))
        train_df, test_df = split_blocks(xl.parse(sheet))
        missing: list = []
        rows_train = collect_rows(extract_files(train_df), "Training", ims_root, missing)
        rows_test = collect_rows(extract_files(test_df), "Classification", ims_root, missing)
        if missing:
            print("[build] ERROR: missing image folders:\n  - " + "\n  - ".join(missing))
            return 2
        write_table(rows_train, out_dir / f"{stem}_training")
        write_table(rows_test, out_dir / f"{stem}_classification")
        print(f"[build] {sheet}: training={len(rows_train)} classification={len(rows_test)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
