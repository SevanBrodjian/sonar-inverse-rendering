# BathCNN – supervised CNN baseline for single-view sonar bathymetry.
# Exposes the three main sub-modules; import them directly as needed.
from .dataset import SonarHeightDataset
from .inference import load_model
from .model import UNet

__all__ = ["SonarHeightDataset", "UNet", "load_model"]
