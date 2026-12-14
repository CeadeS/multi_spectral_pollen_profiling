import torch
import torch.nn as nn
import random

class SpectralJitter(nn.Module):
    """
    Randomly perturb spectral data similar to ColorJitter for RGB images.
    Can be used as a transform in training pipeline.
    
    Args:
        phase_shift (float or tuple): Range of phase shift. If float, shifts by [-phase_shift, phase_shift].
            Default is 0.1 (~similar to 25 degrees hue shift in RGB)
        intensity (float or tuple): Range of intensity jitter. If float, jitters by [1-intensity, 1+intensity].
            Default is 0.2 (similar to brightness in RGB)
        band_ratio (float or tuple): Range of band ratio jitter. If float, jitters by [1-band_ratio, 1+band_ratio].
            Default is 0.2 (similar to saturation in RGB)
        p (float): Probability of applying the transform. Default is 0.7
    """
    def __init__(self, phase_shift=0.05, intensity=0.2, band_ratio=0.2, p=0.7):
        super().__init__()
        self.phase_shift = self._check_input(phase_shift, 0.1, "phase_shift")
        self.intensity = self._check_input(intensity, 0.2, "intensity")
        self.band_ratio = self._check_input(band_ratio, 0.2, "band_ratio")
        self.p = p

    def _check_input(self, value, center, name):
        if isinstance(value, (tuple, list)) and len(value) == 2:
            if not (-2.0 <= value[0] <= 2.0 and -2.0 <= value[1] <= 2.0):
                raise ValueError(f'{name} values should be between -2 and 2')
            return value
        
        if isinstance(value, (int, float)):
            if not 0 <= value <= 2:
                raise ValueError(f'{name} should be between 0 and 2')
            return (-value, value)
            
        raise TypeError(f'{name} should be a single number or a tuple/list')

    def _get_params(self, phase_shift, intensity, band_ratio):
        ph = random.uniform(phase_shift[0], phase_shift[1])
        i = random.uniform(1 + intensity[0], 1 + intensity[1])
        br = random.uniform(1 + band_ratio[0], 1 + band_ratio[1])
        return ph, i, br

    def forward(self, spectral_data):
        """
        Args:
            spectral_data (Tensor): Tensor of shape [C, H, W] where C is number of spectral bands
        Returns:
            Tensor: Transformed spectral data
        """
        if random.random() > self.p:
            return spectral_data

        # Get random transformation parameters
        ph, i, br = self._get_params(self.phase_shift, self.intensity, self.band_ratio)

        # Apply phase shift (circular band shift)
        num_channels = spectral_data.shape[0]
        shift_amount = int(num_channels * ph)
        indices = torch.arange(num_channels)
        shifted_indices = (indices + shift_amount) % num_channels
        transformed = spectral_data[shifted_indices]

        # Apply intensity scaling
        transformed = transformed * i

        # Apply band ratio adjustment (similar to saturation)
        mean = torch.mean(transformed, dim=0, keepdim=True)
        transformed = mean + (transformed - mean) * br

        # Ensure values stay in valid range
        transformed = torch.clamp(transformed, min=0.0, max=1.0)

        return transformed

    def __repr__(self):
        format_string = self.__class__.__name__ + '('
        format_string += f'phase_shift={self.phase_shift}'
        format_string += f', intensity={self.intensity}'
        format_string += f', band_ratio={self.band_ratio}'
        format_string += f', p={self.p})'
        return format_string


# Example usage:
"""
# In your training pipeline:
from torch.utils.data import Dataset
from torchvision.transforms import Compose

transform = Compose([
    RandomApply([
        SpectralJitter(
            phase_shift=0.05,  # Similar to hue in ColorJitter (usually -0.5 to 0.5)
            intensity=0.2,     # Similar to brightness in ColorJitter (usually 0 to 1)
            band_ratio=0.2,    # Similar to saturation in ColorJitter (usually 0 to 1)
        )
    ], p=0.7),
    # Other transforms...
])

# Use in dataset
class SpectralDataset(Dataset):
    def __getitem__(self, idx):
        data = # your spectral data loading here
        if self.transform:
            data = self.transform(data)
        return data
"""