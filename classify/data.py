import numpy as np
import os
import time
import torch
import torch.utils.data
import torchvision
import torchvision.datasets as std_datasets
from PIL import Image
from io import BytesIO
from pandas import read_pickle
from tifffile import imread
from torch import nn
from torch.utils.data import DataLoader, ConcatDataset

from torchvision.transforms.functional import InterpolationMode

from . import presets
import typing

from .utils import _print

from . import utils
from .sampler import RASampler
from . import data_splitter
from collections.abc import Sequence

#def load_tifff(tf):
#    return torch.tensor(imread(BytesIO(tf.read())).astype(np.int32)).float().movedim(-1,0)

def load_tifff(tf: typing.IO):
    return torch.as_tensor(imread(BytesIO(tf.read())).astype(np.uint8)).movedim(-1, 0)


def load_tifff_32(tf):
    return torch.as_tensor(imread(BytesIO(tf.read())).astype(np.int32)).movedim(-1, 0)

def load_png(tf):
    return Image.open(tf).convert('RGB')


def _load_png(tf):
    return torch.as_tensor(np.array(Image.open(tf).convert('RGB'))).movedim(-1, 0)


def load_pickle(p, delimiter):
    return read_pickle(p)


def get_image_load_fn(args):
    dtype = eval(args.im_dtype)

    def _load_tiff(tf: typing.IO):
        return torch.as_tensor(imread(BytesIO(tf.read())).astype(dtype)).movedim(-1, 0)
    load_fn = _load_tiff if args.load_tiff else load_png
    return load_fn


def _get_cache_path(filepath):
    import hashlib

    h = hashlib.sha1(filepath.encode()).hexdigest()
    cache_path = os.path.join("~", ".torch", "vision", "datasets", "imagefolder", h[:10] + ".pt")
    cache_path = os.path.expanduser(cache_path)
    return cache_path

def load_cache_dataset(filepath, args):
    cache_path = _get_cache_path(filepath)
    if os.path.exists(cache_path):
        # Attention, as the transforms are also cached!
        _print(f"Loading dataset_train from {os.path.basename(cache_path)}", quiet=args.quiet)
        dataset, _ = torch.load(cache_path)
        return dataset

def cache_dataset(filepath, dataset, dataset_dir):
    cache_path = _get_cache_path(filepath)

    _print(f"Saving dataset_train to {cache_path}")
    utils.mkdir(os.path.dirname(cache_path))
    utils.save_on_master((dataset, dataset_dir), cache_path)




def load_data(traindir, testdir, args):
    # Data loading code
    random_seed = getattr(args, 'DS_RANDOM_SEED', -1)
    if random_seed != -1:
        np.random.seed(random_seed)
        torch.manual_seed(random_seed)

    _print("Loading data", quiet=args.quiet)

    _print(f"Loading training data {os.path.dirname(traindir)}", quiet=args.quiet)

    cache_path_train = _get_cache_path(traindir)
    cache_path_test = _get_cache_path(testdir)
    if args.cache_dataset and os.path.exists(cache_path_train) and os.path.exists(cache_path_test):
        # Attention, as the transforms are also cached!
        _print(f"Loading dataset_train from {os.path.basename(cache_path_train)}", quiet=args.quiet)
        dataset_train, _ = torch.load(cache_path_train)
        _print(f"Loading dataset_test from {os.path.basename(cache_path_test)}", quiet=args.quiet)
        dataset_test, _ = torch.load(cache_path_test)


    transform_train, transform_test = get_tranforms(args=args)

    if os.path.dirname(traindir) in std_datasets.__dict__.keys():
        dataset_train, dataset_test = get_default_dataset(traindir, testdir, args)
        dataset_train, dataset_test = perform_split(dataset_train, dataset_test, args, transform_train, transform_test)

    elif '.zip' == os.path.basename(os.path.dirname(traindir)[-4:]):
        dataset_train, dataset_test = get_zipdataset(traindir, testdir, args, transform_train, transform_test)
    else:
        dataset_train, dataset_test = get_image_folder_dataset(traindir, testdir, args)
        dataset_train, dataset_test = perform_split(dataset_train, dataset_test, args, transform_train, transform_test)



    if args.cache_dataset:
        _print(f"Saving dataset_train to {cache_path_train}", quiet=args.quiet)
        utils.mkdir(os.path.dirname(cache_path_train))
        utils.save_on_master((dataset_train, traindir), cache_path_train)

        _print(f"Saving dataset_test to {cache_path_test}", quiet=args.quiet)
        utils.mkdir(os.path.dirname(cache_path_test))
        utils.save_on_master((dataset_test, testdir), cache_path_test)

    print(f"Datasets created train:{len(dataset_train)} eval:{len(dataset_test)}")

    if args.data_reduction_to is not None:
        red = float(args.data_reduction_to)
        print(f"data reduced to {args.data_reduction_to}")
        classes = list(set(dataset_train.classes).union(dataset_test.classes))
        indices_train = list(range(int(len(dataset_train)*args.data_reduction_to)))
        indices_test = list(range(int(len(dataset_test)*args.data_reduction_to)))


        dataset_train = torch.utils.data.Subset(dataset_train, indices_train)
        dataset_test = torch.utils.data.Subset(dataset_test, indices_test)
        dataset_train.classes = classes
        dataset_test.classes = classes
        dataset_train.num_classes = len(classes) + 1
        dataset_test.num_classes = len(classes) + 1

    _print("Creating data loaders", quiet=args.quiet)

    if args.distributed:
        if hasattr(args, "ra_sampler") and args.ra_sampler:
            train_sampler = RASampler(dataset_train, shuffle=True, repetitions=args.ra_reps)
        else:
            train_sampler = torch.utils.data.distributed.DistributedSampler(dataset_train)
        test_sampler = torch.utils.data.distributed.DistributedSampler(dataset_test, shuffle=False)
    else:
        train_sampler = torch.utils.data.RandomSampler(dataset_train)
        test_sampler = torch.utils.data.SequentialSampler(dataset_test)

    _print(f"Datasests created  {len(dataset_train)} :: {len(dataset_test)}")
    return dataset_train, dataset_test, train_sampler, test_sampler


def get_image_folder_dataset(traindir, valdir, args, transform_train=None, transform_test=None):
    dataset_train = torchvision.datasets.ImageFolder(
        traindir,
        transform=transform_train,
    )

    dataset_test = torchvision.datasets.ImageFolder(
        valdir,
        transform=transform_test,
    )
    return dataset_train, dataset_test

def get_default_dataset(traindir, testdir, args, transform_train=None, transform_test=None):
    _print(f"Using standard train Dataset {zip_path_train}", quiet=args.quiet)
    ds = std_datasets.__dict__[f'{zip_path_train}']
    dataset_train = ds(
        root=args.info_path,
        download=False,
        train=True,
        transform=transform_train
    )

    _print(f"Using standard test Dataset {zip_path_train}", quiet=args.quiet)
    ds = std_datasets.__dict__[f'{zip_path_train}']
    dataset_test = ds(
        root=args.info_path,
        download=False,
        train=False,
        transform=transform_test,
    )
    return dataset_train, dataset_test


class DatasetWrapper(torch.utils.data.Dataset):
    def __init__(self, dataset, transform=None):
        self.dataset = dataset
        self.transform = transform

    def __getitem__(self, index):
        x, y = self.dataset[index]
        if self.transform:
            x = self.transform(x)
        return x, y

    def __len__(self):
        return len(self.dataset)

def subsample_randomly(dataset_train, dataset_test, args):
    eval_proportion = getattr(args, "eval_proportion", 0.0)
    #classes = list(set(dataset_train.classes).union(set(dataset_test.classes)))
    classes = dataset_train.classes
    ds = ConcatDataset([dataset_train, dataset_test])
    dsl = len(ds)
    train_size = int(dsl*(1-eval_proportion))
    test_size = dsl - train_size
    dataset_train, dataset_test = torch.utils.data.random_split(ds, [train_size, test_size])
    dataset_train.classes = classes
    dataset_test.classes = classes
    return dataset_train, dataset_test

def subsample_kfold(dataset_train, dataset_test, args):
    n_crossval_split = args.n_crossval_split
    n_crossval = args.n_crossval
    assert (n_crossval >2)
    assert n_crossval_split in range(0, n_crossval)
    ##classes = list(set(dataset_train.classes).union(set(dataset_test.classes)))
    classes = dataset_train.classes
    ds = ConcatDataset([dataset_train, dataset_test])
    dsl = len(ds)
    slice_len = dsl // n_crossval
    idx_begin = n_crossval_split * slice_len
    idx_end = idx_begin + slice_len
    indices = torch.randperm(dsl)

    indices_test = indices[idx_begin:idx_end]
    indices_train = torch.cat([indices[:idx_begin], indices[idx_end:]])

    dataset_train = torch.utils.data.Subset(ds, indices_train)
    dataset_test = torch.utils.data.Subset(ds, indices_test)
    dataset_train.classes = classes
    dataset_test.classes = classes
    return dataset_train, dataset_test

def perform_split(dataset_train, dataset_test, args, transform_train, transform_test):

    classes_train, classes_test = dataset_train.classes, dataset_test.classes

    if args.original_split == True:
        dataset_train, dataset_test = DatasetWrapper(dataset_train, transform_train), DatasetWrapper(dataset_test,
                                                                       transform_test)
        dataset_train.classes, dataset_test.classes = classes_train, classes_test
        return dataset_train, dataset_test

    if args.n_crossval is not None:
        _print(f"Subsampling crossval",args.quiet)
        dataset_train, dataset_test =  subsample_kfold(dataset_train, dataset_test, args)
    else:
        _print(f"Subsampling randomly", args.quiet)
        dataset_train, dataset_test =  subsample_randomly(dataset_train, dataset_test, args)



    dataset_train, dataset_test = DatasetWrapper(dataset_train, transform_train), DatasetWrapper(dataset_test,
                                                                                                 transform_test)
    dataset_train.classes, dataset_test.classes = classes_train, classes_test
    return  dataset_train, dataset_test


def get_tranforms(args):
    interpolation = InterpolationMode(args.interpolation)
    # We need a default value for the variables below because args may come
    # from train_quantization.py which doesn't define them.
    auto_augment_policy = getattr(args, "auto_augment", None)
    random_erase_prob = getattr(args, "random_erase", 0.0)
    ra_magnitude = getattr(args, "ra_magnitude", None)
    augmix_severity = getattr(args, "augmix_severity", None)

    val_resize_size, val_crop_size, train_crop_size = (
        args.val_resize_size,
        args.val_crop_size,
        args.train_crop_size,
    )
    

    if args.weights and args.test_only:
        weights = torchvision.models.get_weight(args.weights)
        val_transforms = weights.transforms()
    else:
        val_transforms = presets.get_preset_by_name(f"{args.preset}PresetEval")(
            crop_size=val_crop_size, resize_size=val_resize_size, interpolation=interpolation, g2r=args.g2r, stats=args.stats, selected_channels=args.selected_channels, target_dtype = args.im_dtype
        )
        

    train_transforms = presets.get_preset_by_name(f"{args.preset}PresetTrain")(
        crop_size=train_crop_size,
        interpolation=interpolation,
        auto_augment_policy=auto_augment_policy,
        random_erase_prob=random_erase_prob,
        ra_magnitude=ra_magnitude,
        augmix_severity=augmix_severity,
        g2r=args.g2r, stats=args.stats,
        selected_channels = args.selected_channels,
        target_dtype = args.im_dtype,
        spectral_jitter=args.use_spectral_jitter
    )

    return train_transforms, val_transforms




def get_zipdataset(traindir, valdir, args, transform_train=None, transform_test=None):
    from zipdataset import ImageZipDataset
    load_image = get_image_load_fn(args)
    eval_proportion = getattr(args, "eval_proportion", 0.0)
    info_path_val = getattr(args, "info_path_val", None)

    # Derive ZIP paths for train and eval
    zip_path_train = os.path.dirname(traindir)
    zip_path_test = os.path.dirname(valdir)

    # Optional explicit override for eval ZIP
    data_path_val = getattr(args, 'data_path_val', None)
    if isinstance(data_path_val, str) and os.path.isfile(data_path_val):
        zip_path_test = data_path_val

    if args.stratified_sampling_groups is not None and isinstance(args.stratified_sampling_groups, str):
        print("Using Custom Splitting Method")
        stratified_sampling_groups = eval(args.stratified_sampling_groups)
        custom_split_method = data_splitter.get_datasplitter_by_name(args.custom_split_method)(stratified_sampling_groups, args.sample_count, args.DS_RANDOM_SEED)
    else:
        custom_split_method = None

    #valsplit = "val" ## important

    _print(f'Loading Zip dataset {zip_path_train} with SEED {args.DS_RANDOM_SEED}', quiet=args.quiet)
    _print(os.path.isfile(zip_path_train), quiet=args.quiet)
    assert os.path.isfile(zip_path_train)
    assert os.path.isfile(args.info_path)


    if args.info_path_val is not None:
        assert os.path.isfile(args.info_path_val)
        eval_proportion = 0.
        valsplit = "train"
        # If not explicitly set, infer eval ZIP from metadata name or training->classification
        if not (isinstance(data_path_val, str) and os.path.isfile(data_path_val)):
            try:
                from pathlib import Path as _Path
                m = _Path(args.info_path_val)
                if m.name.endswith('_metadata.pkl') or m.name.endswith('_metadata.csv'):
                    cand = m.with_name(m.name.replace('_metadata.pkl', '.zip').replace('_metadata.csv', '.zip'))
                    if cand.exists():
                        zip_path_test = str(cand)
                if zip_path_test.endswith('_training.zip'):
                    cand2 = zip_path_test.replace('_training.zip', '_classification.zip')
                    if os.path.isfile(cand2):
                        zip_path_test = cand2
            except Exception:
                pass
        assert os.path.isfile(zip_path_test)
    else:
        info_path_val = args.info_path
        valsplit = "val"

    dataset_train= ImageZipDataset(
        zip_path_train, info_path=args.info_path, split='train',
        transform=transform_train,
        load_sample=load_image,
        eval_proportion=eval_proportion,
        load_fn=load_pickle,
        l_key=args.lkey,
        f_key=args.fkey,
        random_seed=args.DS_RANDOM_SEED,
        return_indexes=isinstance(args.write_results, str),
        custom_split_method=custom_split_method,
        n_crossval_split=args.n_crossval_split,
        n_crossval=args.n_crossval
    )

    _print('Loading Zip test-dataset', quiet=args.quiet)
    assert os.path.isfile(zip_path_test)

    assert os.path.isfile(args.info_path)
    _print(f"Set return indexes to {args.write_results}", quiet=args.quiet)
    dataset_test = ImageZipDataset(
        zip_path_test,
        split=valsplit,
        info_path=info_path_val,
        transform=transform_test,
        load_sample=load_image,
        load_fn=load_pickle,
        f_key=args.fkey,
        l_key=args.lkey,
        random_seed=args.DS_RANDOM_SEED,
        eval_proportion=eval_proportion,
        return_indexes=isinstance(args.write_results, str),
        custom_split_method=custom_split_method,
        n_crossval_split=args.n_crossval_split,
        n_crossval=args.n_crossval
    )

    return dataset_train, dataset_test






