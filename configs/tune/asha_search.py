# Hyperparameter search with Ray Tune (ASHA scheduler, see classify.trainfunc.tune_classification).
# Trains on the mixed-domain training set and validates on the honey training set.
# Run with:  train -c configs/tune/asha_search.py
from ray import tune

config = dict(
    tune=True,
    num_samples=2500,                 # number of trials
    model="wide_resnet50_2",
    quiet=True,
    max_num_epochs=50,                # ASHA max_t
    gpus_per_trial=0.2,
    cpus=8,
    epochs=50,
    lr=tune.loguniform(1e-5, 1e-2),
    opt=tune.choice(["sgd", "adamw"]),
    batch_size=tune.choice([32, 64, 128, 256]),
    auto_augment=None,
    random_erase=tune.uniform(0.01, 0.9),
    mixup_alpha=tune.uniform(0.0, 0.9),
    cutmix_alpha=tune.uniform(0.0, 0.9),
    label_smoothing=tune.uniform(0.0, 0.15),
    train_crop_size=tune.qrandint(50, 300),
    val_crop_size=tune.qrandint(50, 300),
    val_resize_size=tune.qrandint(50, 300),
    data_reduction_to=0.5,            # each trial uses a random half of the data
    data_path="data/all_images.zip",
    data_path_val="data/all_images.zip",
    info_path="data/metadata/Model_5_training.pkl",      # mixed domain
    info_path_val="data/metadata/Model_3_training.pkl",  # honey
    lkey="label",
    fkey="filename",
    stats="DEFAULT12",
    preset="NutribeeClassification",
    load_tiff=True,
    im_dtype="np.int32",
    input_channels=12,
    output_dir=None,
)
