from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
import torch
from PIL import Image

from captcha_recognizer.data.labeling import Charset
from captcha_recognizer.data.transforms import ImageTransform


@dataclass(frozen=True)
class Sample:
    image: np.ndarray  # 1xHxW float32
    label: str


class CaptchaDataset:
    def __init__(
        self,
        image_paths: Sequence[Path],
        transform: ImageTransform,
    ) -> None:
        self._image_paths = list(image_paths)
        self._transform = transform

    def __len__(self) -> int:
        return len(self._image_paths)

    def __getitem__(self, idx: int) -> Sample:
        path = self._image_paths[idx]
        label = path.stem
        with Image.open(path) as img:
            image = self._transform(img)
        return Sample(image=image, label=label)


def collate_ctc(
    batch: Sequence[Sample],
    charset: Charset,
) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:

    images = torch.tensor(
        np.stack([s.image for s in batch], axis=0), dtype=torch.float32
    )
    # targets: 1D concat
    encoded = [charset.encode(s.label) for s in batch]
    target_lengths = torch.tensor([len(x) for x in encoded], dtype=torch.long)
    targets = torch.tensor([i for seq in encoded for i in seq], dtype=torch.long)
    return images, targets, target_lengths
