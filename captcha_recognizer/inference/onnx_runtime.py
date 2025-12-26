from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import onnxruntime as ort
from PIL import Image

from captcha_recognizer.data.labeling import Charset
from captcha_recognizer.data.transforms import ImageTransform
from captcha_recognizer.inference.decoder import ctc_greedy_decode


@dataclass(frozen=True)
class OnnxInferConfig:
    onnx_path: Path
    image_size: Tuple[int, int]
    normalize_mean: float
    normalize_std: float
    providers: Sequence[str]


class OnnxCaptchaRecognizer:
    def __init__(self, cfg: OnnxInferConfig, charset: Charset) -> None:
        self._cfg = cfg
        self._charset = charset
        self._transform = ImageTransform(
            image_size=cfg.image_size,
            normalize_mean=cfg.normalize_mean,
            normalize_std=cfg.normalize_std,
        )
        self._session = ort.InferenceSession(
            cfg.onnx_path.as_posix(), providers=list(cfg.providers)
        )
        self._input_name = self._session.get_inputs()[0].name
        self._output_name = self._session.get_outputs()[0].name

    def predict_paths(self, image_paths: Sequence[Path], batch_size: int) -> List[str]:
        preds: List[str] = []
        for start in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[start : start + batch_size]
            batch_arr = np.stack([self._load_one(p) for p in batch_paths], axis=0)
            outputs = self._session.run(
                [self._output_name], {self._input_name: batch_arr}
            )[
                0
            ]  # T,B,C
            preds.extend(ctc_greedy_decode(outputs, self._charset))
        return preds

    def _load_one(self, path: Path) -> np.ndarray:
        with Image.open(path) as img:
            return self._transform(img)
