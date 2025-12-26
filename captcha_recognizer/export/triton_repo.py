from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple


@dataclass(frozen=True)
class TritonRepoConfig:
    onnx_path: Path
    model_repo_dir: Path
    model_name: str = "captcha_crnn"
    max_batch_size: int = 16
    image_size: Tuple[int, int] = (192, 64)  # width,height
    num_classes: int = 0  # set at runtime from charset.num_classes


def build_triton_model_repo(cfg: TritonRepoConfig) -> Path:
    # Creates Triton model repo:
    #   model_repo/<model_name>/1/model.onnx
    #   model_repo/<model_name>/config.pbtxt
    model_dir = cfg.model_repo_dir / cfg.model_name
    version_dir = model_dir / "1"
    version_dir.mkdir(parents=True, exist_ok=True)

    dst_onnx = version_dir / "model.onnx"
    dst_onnx.write_bytes(cfg.onnx_path.read_bytes())

    config = f"""
name: "{cfg.model_name}"
platform: "onnxruntime_onnx"
max_batch_size: {cfg.max_batch_size}
input [
  {{
    name: "images"
    data_type: TYPE_FP32
    dims: [ 1, {cfg.image_size[1]}, -1 ]
  }}
]
output [
  {{
    name: "logits"
    data_type: TYPE_FP32
    dims: [ -1, {cfg.num_classes} ]
  }}
]
instance_group [{{ kind: KIND_CPU }}]
"""
    (model_dir / "config.pbtxt").write_text(config.strip() + "\n", encoding="utf-8")
    return model_dir
