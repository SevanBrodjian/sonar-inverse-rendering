import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


def _read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _find_imaging_sonar_cfg(sonar_config):
    for agent in sonar_config.get("agents", []):
        for s in agent.get("sensors", []):
            if s.get("sensor_type") == "ImagingSonar":
                return s.get("configuration", {})
    raise KeyError("ImagingSonar configuration not found")


class SonarHeightDataset(Dataset):
    """
    Dataset for loading sonar images and corresponding height maps.

    Args:
        data_dirs: List of directories containing sample.npz files
        target_type: 'deviations_m', 'deviations_rad', 'actual_m' or 'actual_rad' - which height map to use as target
        cartesian_shape: (height, width) for cartesian conversion
        transform: Optional transform to apply to images
    """

    def __init__(
        self,
        data_dirs,
        target_type="deviations_m",
        cartesian_shape=(290, 627),
        resize_size=(640, 64),
        transform=None,
        len_dataset=-1,
        specific_samples=None,
    ):
        """
        cartesian_shape: (height, width) for cartesian conversion
        transform: Optional transform to apply to images
        specific_samples: Optional list of sample name substrings to filter by
        """
        self.data_dirs = data_dirs if isinstance(data_dirs, list) else [data_dirs]
        self.target_type = target_type
        self.cartesian_shape = cartesian_shape
        self.resize_size = resize_size
        self.transform = transform
        self.len_dataset = len_dataset
        # Find all sample.npz files
        self.samples = []
        for data_dir in self.data_dirs:
            sample_path = os.path.join(data_dir, "sample.npz")
            if os.path.exists(sample_path):
                self.samples.append(sample_path)
            else:
                # If sample.npz doesn't exist, check if there are subdirectories
                for root, dirs, files in os.walk(data_dir):
                    if "sample.npz" in files:
                        self.samples.append(os.path.join(root, "sample.npz"))

        if len(self.samples) == 0:
            raise ValueError(f"No sample.npz files found in {data_dirs}")

        if specific_samples is not None:
            filtered = []
            for spec in specific_samples:
                for sample in self.samples:
                    if spec in sample:
                        filtered.append(sample)
            self.samples = filtered
            print(f"Filtered to {len(self.samples)} specific samples")

        # print(f"Found {len(self.samples)} samples")

        if self.len_dataset > 0:
            self.samples = list(
                np.random.choice(self.samples, size=self.len_dataset, replace=False)
            )

        # Store default values (will be overridden per-sample if config exists)
        self.default_azi = 120.0
        self.default_minR = 0.0
        self.default_maxR = 50.0
        self.default_phi_min = -60.0
        self.default_phi_max = 60.0

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample_path = self.samples[idx]
        arrays = np.load(sample_path)

        # Try to load sonar config for this specific sample
        sample_dir = os.path.dirname(sample_path)
        sonar_cfg_path = os.path.join(sample_dir, "sonar_config.json")
        texture_cfg_path = os.path.join(sample_dir, "texture_config.json")

        if os.path.exists(sonar_cfg_path) and os.path.exists(texture_cfg_path):
            try:
                sonar_cfg = _read_json(sonar_cfg_path)
                texture_cfg = _read_json(texture_cfg_path)
                amp = float(texture_cfg["amp"])
                cfg = _find_imaging_sonar_cfg(sonar_cfg)
                azi = float(cfg["Azimuth"])
                minR = float(cfg["RangeMin"])
                maxR = float(cfg["RangeMax"])
                phi_min = -azi / 2.0
                phi_max = +azi / 2.0
            except (KeyError, ValueError, FileNotFoundError):
                # Fall back to defaults if config loading fails
                azi = self.default_azi
                minR = self.default_minR
                maxR = self.default_maxR
                phi_min = self.default_phi_min
                phi_max = self.default_phi_max
                amp = -1
        else:
            # Use defaults if config not found
            azi = self.default_azi
            minR = self.default_minR
            maxR = self.default_maxR
            phi_min = self.default_phi_min
            phi_max = self.default_phi_max
            amp = -1
        # Load sonar image (polar coordinates)
        sonar_polar = arrays["sonar"]

        # print(f"sonar_polar.shape: {sonar_polar.shape}")
        sonar = arrays["sonar"]

        # Load target height map
        if self.target_type not in arrays:
            raise KeyError(f"Target '{self.target_type}' not found in {sample_path}")
        target = arrays[self.target_type]

        # Convert to tensors first
        # Add channel dimension: (H, W) -> (1, H, W)
        sonar_tensor = torch.from_numpy(sonar).float().unsqueeze(0)
        target_tensor = torch.from_numpy(target).float().unsqueeze(0)
        if sonar_tensor.shape[1:] != self.resize_size:
            sonar_tensor = F.interpolate(
                sonar_tensor.unsqueeze(0),
                size=self.resize_size,
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
            target_tensor = F.interpolate(
                target_tensor.unsqueeze(0),
                size=self.resize_size,
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)

        # Normalize sonar image to [0, 1]
        sonar_min = sonar_tensor.min()
        sonar_max = sonar_tensor.max()
        if sonar_max > sonar_min:
            sonar_tensor = (sonar_tensor - sonar_min) / (sonar_max - sonar_min)

        # Apply transforms if any
        if self.transform:
            sonar_tensor = self.transform(sonar_tensor)

        amp_tensor = torch.tensor(amp).float().unsqueeze(0)

        return sonar_tensor, target_tensor, amp_tensor
