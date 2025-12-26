from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class ImageTransform:
    image_size: Tuple[int, int]  # (width, height)
    normalize_mean: float
    normalize_std: float

    def __call__(self, img: Image.Image) -> np.ndarray:
        # grayscale, resize, to float32 CHW in [0,1]
        img = img.convert("L").resize(self.image_size, resample=Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0  # H W
        arr = (arr - self.normalize_mean) / self.normalize_std
        arr = np.expand_dims(arr, axis=0)  # 1 H W
        return arr
