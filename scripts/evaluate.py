#!/usr/bin/env python3
"""
Classify a set of images with a trained model and write one CSV row per image.

Examples
--------
Test set of Model 5:
    python scripts/evaluate.py -c configs/final/model_5.py \
        --metadata data/metadata/Model_5_classification.pkl --name test

Complete, unannotated measurements (see scripts/make_unlabeled_metadata.py):
    python scripts/evaluate.py -c configs/final/final_model.py \
        --data data/samples.zip --metadata data/metadata/samples.pkl --name samples --unlabeled

Output, in the run folder of the config (``output_dir``):
    <name>_predictions.csv   metadata columns + pred_label, pred_class, conf, prob_<class>
                             (and correct, if labelled)
    <name>_tmp/              raw batch outputs of the trainer
"""
from __future__ import annotations

import argparse
import glob
import os
import pickle
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from classify.pollen_classes import INDEX_TO_CLASS, NON_TARGET_CLASSES  # noqa: E402


def load_config(path: str) -> dict:
    ns: dict = {}
    exec(Path(path).read_text(), ns)
    return dict(ns["config"])


def run_trainer_eval(config: dict, checkpoint: str, write_prefix: str, workers: int, device: str) -> None:
    from classify.train import train

    config = dict(config, write_results=write_prefix, workers=workers, device=device,
                  test_only=True, resume=checkpoint)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as fh:
        fh.write(f"config = {config!r}\n")
        cfg_path = fh.name
    argv = sys.argv
    try:
        sys.argv = ["train", "-c", cfg_path]
        train()
    finally:
        sys.argv = argv
        os.unlink(cfg_path)


def merge_batches(tmp_dir: str, metadata: pd.DataFrame, unlabeled: bool) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(tmp_dir, "batch_*.pkl")))
    if not files:
        raise SystemExit(f"No batch outputs found in {tmp_dir}")
    outputs, indexes = [], []
    for f in files:
        with open(f, "rb") as fh:
            b = pickle.load(fh)
        outputs.append(b["outputs"])
        indexes.append(b["indexes"])
    logits = np.concatenate(outputs).astype(np.float64)
    idx = np.concatenate(indexes)
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)

    df = metadata.iloc[idx].reset_index().rename(columns={"index": "row"})
    df["pred_label"] = probs.argmax(axis=1)
    df["pred_class"] = df["pred_label"].map(INDEX_TO_CLASS)
    df["conf"] = probs.max(axis=1)
    for k in range(probs.shape[1]):
        df[f"prob_{INDEX_TO_CLASS.get(k, k)}"] = probs[:, k]
    if unlabeled:
        df = df.drop(columns=[c for c in ("label", "class_name") if c in df.columns])
    else:
        df["correct"] = df["pred_label"] == df["label"]
    return df.sort_values("row").reset_index(drop=True)


def report(df: pd.DataFrame) -> None:
    if "correct" not in df.columns:
        shares = df.groupby("folder")["pred_class"].value_counts(normalize=True).unstack(fill_value=0)
        print("Share of predicted classes per folder:")
        print(shares.round(3).to_string())
        return
    pollen = df[~df["class_name"].isin(NON_TARGET_CLASSES)]
    print(f"Accuracy, all images:  {df['correct'].mean() * 100:.2f} % (n={len(df)})")
    print(f"Accuracy, pollen only: {pollen['correct'].mean() * 100:.2f} % (n={len(pollen)})")
    print(df.groupby("class_name")["correct"].agg(["mean", "size"]).rename(columns={"mean": "accuracy", "size": "n"}))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--config", required=True, help="training config, e.g. configs/final/model_5.py")
    ap.add_argument("--metadata", required=True, help="metadata table (.pkl) of the images to classify")
    ap.add_argument("--data", default=None, help="image ZIP (default: data_path of the config)")
    ap.add_argument("--checkpoint", default=None, help="default: <output_dir>/checkpoint.pth")
    ap.add_argument("--name", default="test", help="prefix of the output files")
    ap.add_argument("--unlabeled", action="store_true", help="images have no ground truth")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=None)
    args = ap.parse_args()

    config = load_config(args.config)
    run_dir = Path(config["output_dir"])
    checkpoint = args.checkpoint or str(run_dir / "checkpoint.pth")
    if not Path(checkpoint).is_file():
        raise SystemExit(f"Checkpoint not found: {checkpoint}")

    config["data_path_val"] = args.data or config["data_path"]
    config["info_path_val"] = args.metadata
    config["eval_proportion"] = 0.0
    config["output_dir"] = None  # never overwrite the trained checkpoint
    if args.batch_size:
        config["test_batch_size"] = args.batch_size

    run_dir.mkdir(parents=True, exist_ok=True)
    prefix = str(run_dir / args.name)
    tmp_dir = f"{prefix}_tmp"
    shutil.rmtree(tmp_dir, ignore_errors=True)

    run_trainer_eval(config, checkpoint, prefix, args.workers, args.device)

    df = merge_batches(tmp_dir, pd.read_pickle(args.metadata), args.unlabeled)
    out_csv = f"{prefix}_predictions.csv"
    df.to_csv(out_csv, index=False)
    print(f"Wrote {out_csv}")
    report(df)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
