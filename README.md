# Multispectral pollen profiling

Training and evaluation code for classifying pollen grains in honey from multispectral
imaging flow cytometry (MIFC) images with a convolutional neural network
(Wide ResNet-50-2).

Images are single particles recorded with an ImageStream®X Mk II (12 channels: two
brightfield, one side-scatter and nine fluorescence channels). The code covers

- building training/test tables from an annotation workbook,
- training the eight model configurations,
- predicting annotated test sets and complete, unannotated sample measurements,
- summarising accuracies per model, class and measurement.

## Models

All models share the same architecture and hyperparameters and differ only in their
training data and input channels. Configs are in [`configs/final/`](configs/final).

| Config | Training data | Input channels |
|---|---|---|
| `model_1` | anther pollen | brightfield (Ch1, Ch9) |
| `model_2` | anther pollen | all 12 |
| `model_3` | honey pollen | brightfield (Ch1, Ch9) |
| `model_4` | honey pollen | all 12 |
| `model_5` | anther + honey pollen | brightfield (Ch1, Ch9) |
| `model_6` | anther + honey pollen | all 12 |
| `final_model` | honey pollen (as `model_3`) plus a Rosaceae class | all 12 |
| `final_reduced` | as `final_model` | brightfield (Ch1, Ch9) |

Classes (indices are the same in every model, see [`classify/pollen_classes.py`](classify/pollen_classes.py)):

| 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Brassica | Castanea | Centaurea | Helianthus | Phacelia | Rosaceae | Tilia | beads | no pollen |

## Installation

Python ≥ 3.10. Install PyTorch for your CUDA version first (https://pytorch.org), then:

```bash
git clone https://github.com/CeadeS/multi_spectral_pollen_profiling
cd multi_spectral_pollen_profiling
pip install -e .            # add [tune] for the hyperparameter search
```

This also installs two helper packages (pinned to release `v0.1.0`):

- [RGBTransform](https://github.com/CeadeS/RGBTransform): preprocessing of the
  multispectral TIFFs (removal of defective pixels, background subtraction, masking)
  and the channel/filter layout of the instrument.
- [ImageZipDataset](https://github.com/CeadeS/ImageZipDataset): reads images directly
  from a ZIP archive.

The command `train` (equivalent to `python -m classify.train`) is the training entry point.

## Data

### Images

One TIFF per particle, exported from the instrument's `.cif` files, shaped
`H × W × 24` (12 image channels followed by the 12 segmentation-mask channels).
Put one folder per measurement under `ims/`:

```
ims/
├── Training/<measurement>/image_000000.tif, ...        # images for training
└── Classification/<measurement>/image_000000.tif, ...  # images for testing
```

### Annotation workbook

An `.xlsx` file with one sheet per model (`Model 1` … `Model 6`, `final Model`).
Each sheet lists the measurement folders for that model:

| files | class | number pollen |
|---|---|---|
| `10_4_2022_G09_..._Brassica_tagged.cif` | Brassica | 200 |
| … | … | … |
| `Classification` | | |
| `10_4_2022_G10_..._Brassica_tagged.cif` | Brassica | |

Rows above the `Classification` row are training data (looked up in `ims/Training/`),
rows below are test data (`ims/Classification/`). `number pollen` limits a folder to its
first *N* images (empty or 0: all). Class names must match the table above.

## Usage

### 1. Prepare data

```bash
python scripts/create_image_zip.py --ims ims --out data/all_images.zip
python scripts/build_metadata.py --excel annotations.xlsx --ims-root ims --out data/metadata
```

`data/metadata/` then holds `<Model>_training.pkl` and `<Model>_classification.pkl`
(plus CSV copies) with the columns `filename` (path inside the ZIP), `label`,
`class_name` and `folder`.

### 2. Train

```bash
train -c configs/final/model_5.py          # one model, output in runs/model_5/
bash scripts/train_all.sh 2                 # all eight, two at a time; logs in runs/logs/
```

The training table is split 95 % / 5 % (fixed seed) into training and validation data;
the validation accuracy is reported after every epoch. Each run folder contains
`checkpoint.pth` (last epoch) and `model_<epoch>.pth`.

### 3. Evaluate on the test sets

```bash
python scripts/evaluate.py -c configs/final/model_5.py \
    --metadata data/metadata/Model_5_classification.pkl --name test
bash scripts/evaluate_all.sh               # all models, then runs/summary.csv
```

`runs/<model>/test_predictions.csv` has one row per image: the metadata columns,
predicted class, confidence, the probability of every class and whether the prediction
is correct. `scripts/summarize.py` combines these files into per-model and per-class
accuracies (`runs/summary.csv`) and per-measurement accuracies
(`runs/summary_per_folder.csv`); beads and non-pollen particles are left out unless
`--all-classes` is given.

### 4. Classify complete samples

For measurements without annotation, pack the exported images into a ZIP
(`<measurement>/<image>.tif`), create a metadata table and predict:

```bash
python scripts/make_unlabeled_metadata.py data/samples.zip data/metadata/samples.pkl
python scripts/evaluate.py -c configs/final/final_model.py \
    --data data/samples.zip --metadata data/metadata/samples.pkl --name samples --unlabeled
```

The script prints the share of every predicted class per measurement and writes
`runs/final_model/samples_predictions.csv`.

`evaluate.py` uses the GPU by default (`--device cpu` to run without one) and reads
`<output_dir>/checkpoint.pth` unless `--checkpoint` is given. Like training, it expects the
model's training table from the config to exist.

### 5. Hyperparameter search (optional)

[`configs/tune/asha_search.py`](configs/tune/asha_search.py) defines a Ray Tune search
with the ASHA scheduler over learning rate, optimizer, batch size, MixUp, CutMix,
random erasing, label smoothing and crop sizes:

```bash
pip install -e ".[tune]"
train -c configs/tune/asha_search.py
```

## Training details

| | |
|---|---|
| Architecture | `torchvision` Wide ResNet-50-2, first convolution adapted to the number of input channels, trained from scratch |
| Optimizer | AdamW, learning rate 3·10⁻⁴, weight decay 0.005 |
| Schedule | 100 epochs, 5 epochs linear warm-up, then cosine annealing to 0 |
| Batch size | 64, automatic mixed precision |
| Loss | cross-entropy, label smoothing 0.025 |
| Regularisation | MixUp (α = 0.4) or CutMix (α = 0.2) per batch, random erasing (p = 0.05) |

Per image, training applies: random resized crop to 288 px (scale 0.08–1) on the raw
24-channel image → removal of saturated pixels, background subtraction and masking with
the particle mask (RGBTransform) → channel selection → random horizontal flip → random
rotation (±45°) → normalisation (mean 0.5, std 0.5) → random erasing → instance
normalisation of every image.
Evaluation resizes to 320 px, center-crops 288 px and applies the same preprocessing
without random augmentation.

## Repository layout

```
classify/            training package (data loading, presets, training loop)
configs/final/       configs of the eight models
configs/tune/        Ray Tune hyperparameter search
scripts/             data preparation, training/evaluation runners, summaries
```

## Acknowledgements

The training loop and several helpers in `classify/` (`trainfunc.py`, `presets.py`,
`transforms.py`, `utils.py`, `sampler.py`) are adapted from the
[torchvision classification reference scripts](https://github.com/pytorch/vision/tree/main/references/classification)
(BSD 3-Clause, © Soumith Chintala 2016).

## License

ISC, see [LICENSE](LICENSE). The parts adapted from torchvision keep their BSD 3-Clause
notice, see [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
