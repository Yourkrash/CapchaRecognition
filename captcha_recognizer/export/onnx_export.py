from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import torch

from captcha_recognizer.models.crnn import Crnn, CrnnConfig


@dataclass(frozen=True)
class OnnxExportConfig:
    checkpoint_path: Path
    onnx_path: Path
    image_size: Tuple[int, int]  # (width, height)
    opset: int = 17


def export_onnx(cfg: OnnxExportConfig, model_cfg: CrnnConfig) -> None:
    model = Crnn(model_cfg)
    ckpt = torch.load(cfg.checkpoint_path, map_location="cpu")
    state_dict = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    # remove "model." prefix if present
    cleaned = {}
    for k, v in state_dict.items():
        cleaned[k.replace("model.", "", 1)] = v
    model.load_state_dict(cleaned, strict=True)
    model.eval()

    dummy = torch.randn(1, 1, cfg.image_size[1], cfg.image_size[0], dtype=torch.float32)
    cfg.onnx_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy,
        cfg.onnx_path.as_posix(),
        input_names=["images"],
        output_names=["logits"],
        opset_version=cfg.opset,
        dynamic_axes={
            "images": {0: "batch", 3: "width"},
            "logits": {1: "batch", 0: "time"},
        },
    )
