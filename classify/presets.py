import torch
from rgb_transform import PreprocessingPipeline, cs_uhd
from torchvision.transforms import autoaugment, transforms
from torchvision.transforms.functional import InterpolationMode
from .augmentations import  SpectralJitter
import torch
import torch.nn as nn
import random

CIFAR10 = dict(mean=torch.tensor([0.485, 0.456, 0.406]), std=torch.tensor([0.229, 0.224, 0.225]))
CIFAR100 = CIFAR10
IMAGENET = dict(mean=torch.tensor([0.491, 0.482, 0.446]), std=torch.tensor([0.247, 0.243, 0.261]))
DEFAULT12 = dict(mean=torch.tensor([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]), std=torch.tensor([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]))
DEFAULT = dict(mean=torch.tensor([0.5, 0.5, 0.5]), std=torch.tensor([0.5, 0.5, 0.5]))


def get_module(use_v2):
    # We need a protected import to avoid the V2 warning in case just V1 is used
    if use_v2:
        import torchvision.transforms.v2

        return torchvision.transforms.v2
    else:
        import torchvision.transforms

        return torchvision.transforms

def to_uint8(im, target_dtype):
    if target_dtype in [torch.uint8, torch.uint8]:
        return im
    elif target_dtype in [np.int32, torch.int32]:
        # case if data is uint16 in tiff files
        return torch.as_tensor((im / 257 ), torch.uint8) # 65535 / 255
    else:
        return NotImplementedError

def get_stats(stats):
    if stats.upper() not in ['IMAGENET', 'CIFAR100', 'CIFAR10', 'DEFAULT', 'DEFAULT12']:
        stats = torch.load(stats, weights_only=False)
    else:
        stats = eval(stats)
    return stats['mean'], stats['std']


class DefaultClassificationPresetTrain:
    # Note: this transform assumes that the input to forward() are always PIL
    # images, regardless of the backend parameter. We may change that in the
    # future though, if we change the output type from the dataset.
    def __init__(
            self,
            *,
            crop_size,
            interpolation=InterpolationMode.BILINEAR,
            hflip_prob=0.5,
            auto_augment_policy=None,
            ra_magnitude=9,
            augmix_severity=3,
            random_erase_prob=0.0,
            backend="pil",
            use_v2=False,
            g2r=False,
			aug_scale=0.08,
            stats="IMAGENET",
            selected_channels=None,
            target_dtype = torch.uint8, **kwargs
    ):
        mean, std = get_stats(stats)
        T = get_module(use_v2)

        transforms = []
        backend = backend.lower()
        if backend == "tensor":
            transforms.append(T.PILToTensor())
        elif backend != "pil":
            raise ValueError(f"backend can be 'tensor' or 'pil', but got {backend}")

        transforms.append(T.RandomResizedCrop(crop_size,scale=(aug_scale, 1.0),interpolation=interpolation, antialias=True))
        if hflip_prob > 0:
            transforms.append(T.RandomHorizontalFlip(hflip_prob))
        if auto_augment_policy is not None:
            if auto_augment_policy == "ra":
                transforms.append(T.RandAugment(interpolation=interpolation, magnitude=ra_magnitude))
            elif auto_augment_policy == "ta_wide":
                transforms.append(T.TrivialAugmentWide(interpolation=interpolation))
            elif auto_augment_policy == "augmix":
                transforms.append(T.AugMix(interpolation=interpolation, severity=augmix_severity))
            else:
                aa_policy = T.AutoAugmentPolicy(auto_augment_policy)
                transforms.append(T.AutoAugment(policy=aa_policy, interpolation=interpolation))

        if backend == "pil":
            transforms.append(T.PILToTensor())

        transforms.extend(
            [
                T.ToDtype(torch.float, scale=True) if use_v2 else T.ConvertImageDtype(torch.float),
                T.Normalize(mean=mean, std=std),
            ]
        )
        if random_erase_prob > 0:
            transforms.append(T.RandomErasing(p=random_erase_prob))

        if use_v2:
            transforms.append(T.ToPureTensor())

        self.transforms = T.Compose(transforms)

    def __call__(self, img):
        return self.transforms(img)


class DefaultClassificationPresetEval:
    def __init__(
            self,
            *,
            crop_size,
            resize_size=256,
            interpolation=InterpolationMode.BILINEAR,
            backend="pil",
            use_v2=False,
            g2r=False,
            stats="IMAGENET",
            selected_channels=None,
            target_dtype = torch.uint8, **kwargs
    ):
        mean, std = get_stats(stats)
        T = get_module(use_v2)
        transforms = []
        backend = backend.lower()
        if backend == "tensor":
            transforms.append(T.PILToTensor())
        elif backend != "pil":
            raise ValueError(f"backend can be 'tensor' or 'pil', but got {backend}")

        transforms += [
            T.Resize(resize_size, interpolation=interpolation, antialias=True),
            T.CenterCrop(crop_size),
        ]

        if backend == "pil":
            transforms.append(T.PILToTensor())

        transforms += [
            T.ToDtype(torch.float, scale=True) if use_v2 else T.ConvertImageDtype(torch.float),
            T.Normalize(mean=mean, std=std),
        ]

        if use_v2:
            transforms.append(T.ToPureTensor())

        self.transforms = T.Compose(transforms)

    def __call__(self, img):
        return self.transforms(img)


import numpy as np


class _ClassificationPresetTrain:
    def __init__(
            self,
            *,
            crop_size,
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
            interpolation=InterpolationMode.BILINEAR,
            hflip_prob=0.5,
            auto_augment_policy=None,
            ra_magnitude=9,
            augmix_severity=3,
            random_erase_prob=0.0,
            g2r=False, **kwargs
    ):
        trans = [transforms.PILToTensor(), transforms.Lambda(lambda x: x.repeat(3, 1, 1)),
                 transforms.ConvertImageDtype(torch.uint8), transforms.ToPILImage()] if g2r else []

        if crop_size > 0:
            trans += [transforms.RandomResizedCrop(crop_size, antialias=True)]
        if hflip_prob > 0:
            trans.append(transforms.RandomHorizontalFlip(hflip_prob))
        if auto_augment_policy is not None:
            if auto_augment_policy == "ra":
                trans.append(autoaugment.RandAugment(magnitude=ra_magnitude))
            elif auto_augment_policy == "ta_wide":
                trans.append(autoaugment.TrivialAugmentWide())
            elif auto_augment_policy == "augmix":
                trans.append(autoaugment.AugMix(severity=augmix_severity))
            else:
                aa_policy = autoaugment.AutoAugmentPolicy(auto_augment_policy)
                trans.append(autoaugment.AutoAugment(policy=aa_policy))
        trans.extend(
            [
                transforms.PILToTensor(),
                transforms.ConvertImageDtype(torch.float),  ## TODO FIX
                transforms.Normalize(mean=mean, std=std),
            ]
        )
        if random_erase_prob > 0:
            trans.append(transforms.RandomErasing(p=random_erase_prob))

        self.transforms = transforms.Compose(trans)

    def __call__(self, img):
        return self.transforms(img)


class _ClassificationPresetEval:
    def __init__(
            self,
            crop_size,
            resize_size=256,
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
            interpolation=InterpolationMode.BILINEAR,
            g2r=False, **kwargs
    ):
        trans = [transforms.PILToTensor(), transforms.Lambda(lambda x: x.repeat(3, 1, 1)),
                 transforms.ConvertImageDtype(torch.uint8), transforms.ToPILImage()] if g2r else []
        trans += [
            transforms.Resize(resize_size, antialias=True),
            transforms.CenterCrop(crop_size),
            transforms.PILToTensor(),
            transforms.ConvertImageDtype(torch.float),  ## TODO FIX
            transforms.Normalize(mean=mean, std=std),
        ]
        self.transforms = transforms.Compose(trans)

    def __call__(self, img):
        return self.transforms(img)


def prepare_pipeline_output(im):
    return transforms.functional.to_tensor(pipeline(im).numpy().T)


class NutribeeRGBClassificationPresetTrain:
    def __init__(
            self,
            *,
            crop_size,
            interpolation=InterpolationMode.BILINEAR,
            rand_rot=45,
            hflip_prob=0.5,
            auto_augment_policy=None,
            ra_magnitude=9,
            augmix_severity=3,
            random_erase_prob=0.1,
            to_rgb=False,
            to_grey=False,
			aug_scale=0.08,
            return_original_channels=True,
            stats="DEFAULT",
            selected_channels=None,
            g2r=False,
            target_dtype = torch.uint8, **kwargs
    ):
        self.p = NutribeeClassificationPresetTrain(crop_size=crop_size,
                                                   interpolation=interpolation,
                                                   rand_rot=rand_rot,
                                                   hflip_prob=hflip_prob,
                                                   auto_augment_policy=auto_augment_policy,
                                                   ra_magnitude=augmix_severity,
                                                   augmix_severity=augmix_severity,
                                                   random_erase_prob=random_erase_prob,
												   aug_scale=aug_scale,
                                                   to_rgb=True,
                                                   to_grey=False,
                                                   return_original_channels=False,
                                                   stats="DEFAULT",
                                                   g2r=g2r)
        self.transforms = self.p

    def __call__(self, img):
        return self.transforms(img)



class NutribeeClassificationPresetTrain:
    def __init__(
            self,
            *,
            crop_size,
            interpolation=InterpolationMode.BILINEAR,
            rand_rot=45,
            hflip_prob=0.5,
            auto_augment_policy=None,
            ra_magnitude=9,
            augmix_severity=3,
            random_erase_prob=0.1,
            to_rgb=False,
            to_grey=False,
			aug_scale=0.08,
            return_original_channels=True,
            stats="IMAGENET",
            selected_channels=None,
            g2r=False,
            spectral_jitter=False,
            target_dtype = torch.uint8, **kwargs
    ):
        mean, std = get_stats(stats)

        trans = []
        if crop_size > 0:
            trans += [transforms.RandomResizedCrop(crop_size,scale=(aug_scale, 1.0), antialias=True)]
        else:
            trans += [transforms.CenterCrop(-crop_size,scale=(aug_scale, 1.0), interpolation=interpolation, antialias=True)]
        if selected_channels != None:
            trans.append(PreprocessingPipeline(cs=cs_uhd, apply_mask=True, return_original_channels=True))
            indexes = torch.tensor(selected_channels, dtype=torch.long)
            trans.append(lambda im: im[indexes])
            mean = mean[selected_channels]
            std = std[selected_channels]
        elif to_rgb:
            trans.append(PreprocessingPipeline(cs=cs_uhd, cams=1))
            trans.append(lambda im: im[0])
            # trans.append(transforms.ColorJitter()) # TODO ADDITIONAL JITTER
        elif to_grey:
            trans.append(PreprocessingPipeline(cs=cs_uhd, to_grey=True))
        elif return_original_channels:
            trans.append(PreprocessingPipeline(cs=cs_uhd, return_original_channels=True))

        if hflip_prob > 0:
            trans.append(transforms.RandomHorizontalFlip(hflip_prob))
        if auto_augment_policy is not None:
            if auto_augment_policy == "no":
                pass
            elif auto_augment_policy == "ra":
                trans.append(autoaugment.RandAugment(magnitude=ra_magnitude))
            elif auto_augment_policy == "ta_wide":
                trans.append(autoaugment.TrivialAugmentWide())
            elif auto_augment_policy == "augmix":
                trans.append(autoaugment.AugMix(severity=augmix_severity))
            else:
                aa_policy = autoaugment.AutoAugmentPolicy(auto_augment_policy)
                trans.append(autoaugment.AutoAugment(policy=aa_policy))
        trans.extend(
            [
                transforms.RandomRotation(rand_rot),
                transforms.ConvertImageDtype(torch.float),
                transforms.Normalize(mean=mean, std=std),
            ]
        )
        if spectral_jitter:
            trans.append(SpectralJitter(phase_shift=0.05, intensity=0.15, band_ratio=0.15, p=0.7))
        if random_erase_prob > 0:
            trans.append(transforms.RandomErasing(p=random_erase_prob))

        self.transforms = transforms.Compose(trans)

    def __call__(self, img):
        return self.transforms(img)


class NutribeeRGBClassificationPresetEval:
    def __init__(
            self,
            crop_size,
            resize_size=256,
            interpolation=InterpolationMode.BILINEAR,
            to_rgb=True,
            to_grey=False,
            return_original_channels=False,
            stats="DEFAULT",
            selected_channels=None,
            target_dtype=torch.uint8,
            g2r=False, **kwargs
    ):
        self.p = NutribeeClassificationPresetEval(crop_size=crop_size,
                                                  resize_size=resize_size,
                                                  interpolation=interpolation,
                                                  to_rgb=to_rgb,
                                                  to_grey=to_grey,
                                                  return_original_channels=return_original_channels,
                                                  stats="DEFAULT",
                                                  selected_channels=None,
                                                  g2r=g2r)
        self.transforms = self.p

    def __call__(self, img):
        return self.transforms(img)


class NutribeeClassificationPresetEval:
    def __init__(
            self,
            crop_size,
            resize_size=256,
            interpolation=InterpolationMode.BILINEAR,
            to_rgb=False,
            to_grey=False,
            return_original_channels=True,
            stats="IMAGENET",
            selected_channels=None,
            g2r=False,
            target_dtype = torch.uint8, **kwargs
    ):
        mean, std = get_stats(stats)

        trans = [
            transforms.Resize(resize_size, antialias=True),
            transforms.CenterCrop(crop_size)]
        if selected_channels != None:
            trans.append(PreprocessingPipeline(cs=cs_uhd, apply_mask=True, return_original_channels=True))
            indexes = torch.tensor(selected_channels, dtype=torch.long)
            trans.append(lambda im: im[indexes])
            mean = mean[selected_channels]
            std = std[selected_channels]
        elif to_rgb:
            trans.append(PreprocessingPipeline(cs=cs_uhd, cams=1))
            trans.append(lambda im: im[0])
        elif to_grey:
            trans.append(PreprocessingPipeline(cs=cs_uhd, to_grey=True))
        elif return_original_channels:
            trans.append(PreprocessingPipeline(cs=cs_uhd, apply_mask=True, return_original_channels=True))

        trans.extend([
            transforms.ConvertImageDtype(torch.float),
            transforms.Normalize(mean=mean, std=std),
        ])
        self.transforms = transforms.Compose(
            trans
        )

    def __call__(self, img):
        return self.transforms(img)


def get_preset_by_name(preset_name):
    return eval(preset_name)
