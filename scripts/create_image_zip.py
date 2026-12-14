#!/usr/bin/env python3
"""
Pack all exported particle images into one ZIP archive.

Expected input layout (one folder per measurement / .cif file):
  ims/Training/<CIF>/<image>.tif
  ims/Classification/<CIF>/<image>.tif

Inner paths follow:
  Training/<CIF>/<image_XXXX.tif>
  Classification/<CIF>/<image_XXXX.tif>

This allows addressing any subset purely via metadata (filename column) without
needing per-model/per-split ZIPs.

Handles both layouts:
- ims/<split>/<CIF>/*.tif
- ims/<split>/<CIF>/<anything>/*.tif (nested one level)
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path


def iter_images(ims_root: Path):
    """Yield tuples: (inner_arcname: str, src_path: Path)."""
    for split in ("Training", "Classification"):
        split_dir = ims_root / split
        if not split_dir.exists():
            continue
        # Layout A: ims/<split>/<CIF>/*.tif
        for p in split_dir.glob("*/*.tif"):
            try:
                rel = p.relative_to(ims_root)
            except Exception:
                continue
            parts = rel.parts  # (split, cif, image)
            if len(parts) != 3:
                continue
            split_name, cif_name, image_name = parts
            yield f"{split_name}/{cif_name}/{image_name}", p
        # Layout B: ims/<split>/<CIF>/<anything>/*.tif
        for p in split_dir.glob("*/*/*.tif"):
            try:
                rel = p.relative_to(ims_root)
            except Exception:
                continue
            parts = rel.parts  # (split, cif, nested, image)
            if len(parts) < 4:
                continue
            split_name = parts[0]
            cif_name = parts[1]
            image_name = parts[-1]
            yield f"{split_name}/{cif_name}/{image_name}", p


def build_zip(ims_root: Path, out_zip: Path, compression: int = zipfile.ZIP_DEFLATED) -> None:
    ims_root = ims_root.resolve()
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    for _ in iter_images(ims_root):
        total += 1
    written = 0

    with zipfile.ZipFile(out_zip, "w", compression=compression) as zf:
        for inner, src in iter_images(ims_root):
            zf.write(src, inner)
            written += 1
            if written % 10000 == 0:
                print(f"  Wrote {written}/{total} files...")

    print(f"Done. {written} files written to {out_zip}.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Create a single monolithic ZIP from ims/*")
    ap.add_argument("--ims", type=Path, default=Path("ims"), help="ims root directory")
    ap.add_argument("--out", type=Path, default=Path("data/all_images.zip"), help="output zip path")
    args = ap.parse_args(argv)

    if not args.ims.exists():
        print(f"ERROR: ims root not found: {args.ims}", file=sys.stderr)
        return 2
    print(f"Building monolithic ZIP from {args.ims} -> {args.out}")
    build_zip(args.ims, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
