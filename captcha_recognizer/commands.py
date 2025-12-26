from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List, Optional

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

from captcha_recognizer.data.dvc_utils import ensure_data_available
from captcha_recognizer.data.labeling import (
    charset_from_index_to_char,
    infer_charset_from_filenames,
    train_val_split,
)
from captcha_recognizer.data.transforms import ImageTransform
from captcha_recognizer.export.onnx_export import OnnxExportConfig
from captcha_recognizer.export.onnx_export import export_onnx as _export_onnx
from captcha_recognizer.utils.paths import default_plots_dir, repo_root


def _load_cfg(config_name: str, overrides: Optional[List[str]] = None) -> DictConfig:
    cfg_dir = (repo_root() / "configs").as_posix()
    with initialize_config_dir(config_dir=cfg_dir, version_base=None):
        cfg = compose(config_name=config_name, overrides=overrides or [])
    return cfg


def download_data(overrides: Optional[List[str]] = None) -> None:
    """Runs DVC stage get_data (download dataset into data/raw)."""
    from dvc.repo import Repo  # type: ignore

    _ = overrides  # kept for symmetry
    Repo(Path(".")).reproduce("get_data")


def train(overrides: Optional[List[str]] = None) -> None:
    cfg = _load_cfg("train", overrides)

    raw_dir = Path(cfg.data.raw_dir)
    ensure_data_available(raw_dir)

    # Training imports (only available with `--with train`)
    from pytorch_lightning import Trainer
    from pytorch_lightning.callbacks import ModelCheckpoint
    from pytorch_lightning.loggers import MLFlowLogger
    from torch.utils.data import DataLoader

    from captcha_recognizer.data.dataset import CaptchaDataset, collate_ctc
    from captcha_recognizer.lightning.callbacks import MlflowAndPlotsCallback
    from captcha_recognizer.lightning.module import CaptchaLightningModule, OptimConfig
    from captcha_recognizer.models.crnn import CrnnConfig
    from captcha_recognizer.utils.seed import seed_everything

    seed_everything(int(cfg.train.seed))

    image_paths = sorted(raw_dir.glob("*.png"))
    if not image_paths:
        raise FileNotFoundError(f"No PNG files found in {raw_dir}")

    train_paths, val_paths = train_val_split(
        image_paths=image_paths,
        val_fraction=float(cfg.data.val_fraction),
        seed=int(cfg.train.seed),
    )
    charset = infer_charset_from_filenames(train_paths)

    transform = ImageTransform(
        image_size=(
            int(cfg.preprocessing.image_width),
            int(cfg.preprocessing.image_height),
        ),
        normalize_mean=float(cfg.preprocessing.normalize_mean),
        normalize_std=float(cfg.preprocessing.normalize_std),
    )

    train_ds = CaptchaDataset(train_paths, transform=transform)
    val_ds = CaptchaDataset(val_paths, transform=transform)

    def collate(batch):
        return collate_ctc(batch, charset=charset)

    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg.train.batch_size),
        shuffle=True,
        num_workers=int(cfg.train.num_workers),
        collate_fn=collate,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(cfg.train.batch_size),
        shuffle=False,
        num_workers=int(cfg.train.num_workers),
        collate_fn=collate,
    )

    model_cfg = CrnnConfig(
        num_classes=charset.num_classes,
        cnn_channels=int(cfg.model.cnn_channels),
        lstm_hidden=int(cfg.model.lstm_hidden),
        lstm_layers=int(cfg.model.lstm_layers),
        dropout=float(cfg.model.dropout),
    )
    optim_cfg = OptimConfig(
        lr=float(cfg.optim.lr), weight_decay=float(cfg.optim.weight_decay)
    )
    module = CaptchaLightningModule(
        model_cfg=model_cfg, optim_cfg=optim_cfg, charset=charset
    )

    # Save training metadata for inference (charset + preprocessing)
    artifacts_dir = Path(cfg.artifacts.dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    (artifacts_dir / "charset.json").write_text(
        json.dumps(charset.index_to_char, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (artifacts_dir / "preprocessing.json").write_text(
        json.dumps(
            {
                "image_width": int(cfg.preprocessing.image_width),
                "image_height": int(cfg.preprocessing.image_height),
                "normalize_mean": float(cfg.preprocessing.normalize_mean),
                "normalize_std": float(cfg.preprocessing.normalize_std),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    mlflow_logger = MLFlowLogger(
        tracking_uri=str(cfg.mlflow.tracking_uri),
        experiment_name=str(cfg.mlflow.experiment_name),
        run_name=str(cfg.mlflow.run_name),
    )
    mlflow_logger.log_hyperparams(OmegaConf.to_container(cfg, resolve=True))

    ckpt_cb = ModelCheckpoint(
        dirpath=artifacts_dir / "checkpoints",
        filename="best",
        monitor="val/cer",
        mode="min",
        save_top_k=1,
    )

    plots_cb = MlflowAndPlotsCallback(plots_dir=default_plots_dir())

    trainer = Trainer(
        max_epochs=int(cfg.train.max_epochs),
        accelerator=str(cfg.train.accelerator),
        devices=cfg.train.devices,
        precision=str(cfg.train.precision),
        logger=[mlflow_logger],
        callbacks=[ckpt_cb, plots_cb],
        log_every_n_steps=int(cfg.train.log_every_n_steps),
    )

    trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=val_loader)

    # Convenience pointer for downstream steps
    best = ckpt_cb.best_model_path
    (artifacts_dir / "best_checkpoint.txt").write_text(best + "\n", encoding="utf-8")

    if bool(cfg.train.export_onnx_after_fit):
        export_cfg = OnnxExportConfig(
            checkpoint_path=Path(best),
            onnx_path=artifacts_dir / "model.onnx",
            image_size=(
                int(cfg.preprocessing.image_width),
                int(cfg.preprocessing.image_height),
            ),
            opset=17,
        )
        _export_onnx(export_cfg, model_cfg=model_cfg)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def export_onnx(
    checkpoint_path: str | None = None,
    onnx_path: str | None = None,
    overrides: list[str] | None = None,
) -> None:
    """
    Export best checkpoint to ONNX.
    By default tries artifacts/checkpoints/*.ckpt and saves to artifacts/model.onnx
    """
    # lazy imports чтобы не тащить training зависимости в любой запуск CLI
    import inspect

    from hydra import compose, initialize_config_dir

    from captcha_recognizer.export.onnx_export import OnnxExportConfig
    from captcha_recognizer.export.onnx_export import export_onnx as _export_onnx
    from captcha_recognizer.utils.paths import default_artifacts_dir

    artifacts_dir = default_artifacts_dir()
    checkpoints_dir = artifacts_dir / "checkpoints"

    if checkpoint_path is None:
        candidates = sorted(checkpoints_dir.glob("*.ckpt"))
        if not candidates:
            raise FileNotFoundError(
                f"No checkpoints found in {checkpoints_dir}. "
                "Run training first or pass --checkpoint_path."
            )
        checkpoint_file = candidates[-1]
    else:
        checkpoint_file = Path(checkpoint_path)

    if onnx_path is None:
        onnx_file = artifacts_dir / "model.onnx"
    else:
        onnx_file = Path(onnx_path)

    export_cfg = OnnxExportConfig()

    cfg: Any | None = None
    config_dir = _repo_root() / "configs"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = compose(config_name="train", overrides=overrides or [])

    kwargs: dict[str, Any] = {
        "checkpoint_path": checkpoint_file,
        "ckpt_path": checkpoint_file,
        "onnx_path": onnx_file,
        "output_path": onnx_file,
        "export_cfg": export_cfg,
        "cfg": cfg,
        "artifacts_dir": artifacts_dir,
        "model_cfg": getattr(cfg, "model", None),
    }

    sig = inspect.signature(_export_onnx)
    filtered = {
        k: v for k, v in kwargs.items() if k in sig.parameters and v is not None
    }
    _export_onnx(**filtered)


def build_triton_repo(overrides: Optional[List[str]] = None) -> None:
    cfg = _load_cfg("serving_triton", overrides)
    import json

    from captcha_recognizer.export.triton_repo import (
        TritonRepoConfig,
        build_triton_model_repo,
    )

    artifacts_dir = Path(cfg.artifacts.dir)
    index_to_char = json.loads(
        (artifacts_dir / "charset.json").read_text(encoding="utf-8")
    )
    num_classes = len(index_to_char) + 1

    triton_cfg = TritonRepoConfig(
        onnx_path=Path(cfg.serving.onnx_path),
        model_repo_dir=Path(cfg.serving.model_repo_dir),
        model_name=str(cfg.serving.model_name),
        max_batch_size=int(cfg.serving.max_batch_size),
        image_size=(
            int(cfg.preprocessing.image_width),
            int(cfg.preprocessing.image_height),
        ),
        num_classes=num_classes,
    )
    build_triton_model_repo(triton_cfg)


def infer(overrides: Optional[List[str]] = None) -> None:
    cfg = _load_cfg("infer", overrides)
    import csv
    import json

    raw_dir = Path(cfg.data.raw_dir)
    ensure_data_available(raw_dir)

    artifacts_dir = Path(cfg.artifacts.dir)
    index_to_char = json.loads(
        (artifacts_dir / "charset.json").read_text(encoding="utf-8")
    )
    charset = charset_from_index_to_char(index_to_char)

    onnx_path = Path(cfg.infer.onnx_path)
    if onnx_path.as_posix() == "AUTO":
        onnx_path = artifacts_dir / "model.onnx"

    from captcha_recognizer.inference.onnx_runtime import (
        OnnxCaptchaRecognizer,
        OnnxInferConfig,
    )

    infer_cfg = OnnxInferConfig(
        onnx_path=onnx_path,
        image_size=(
            int(cfg.preprocessing.image_width),
            int(cfg.preprocessing.image_height),
        ),
        normalize_mean=float(cfg.preprocessing.normalize_mean),
        normalize_std=float(cfg.preprocessing.normalize_std),
        providers=list(cfg.infer.providers),
    )
    model = OnnxCaptchaRecognizer(infer_cfg, charset=charset)

    input_dir = Path(cfg.infer.input_dir)
    input_dir.mkdir(parents=True, exist_ok=True)
    image_paths = sorted(input_dir.glob("*.png"))
    if not image_paths:
        import shutil

        paths_raw = sorted(raw_dir.glob("*.png"))
        for p in paths_raw[: min(32, len(paths_raw))]:
            shutil.copy2(p, input_dir / p.name)
        image_paths = sorted(input_dir.glob("*.png"))

    if not image_paths:
        raise FileNotFoundError(f"No PNG files found in {input_dir}")

    preds = model.predict_paths(image_paths, batch_size=int(cfg.infer.batch_size))

    output_path = Path(cfg.infer.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "prediction"])
        for path, pred in zip(image_paths, preds):
            writer.writerow([path.name, pred])


def main() -> None:
    import fire

    fire.Fire(
        {
            "download_data": download_data,
            "train": train,
            "export_onnx": export_onnx,
            "build_triton_repo": build_triton_repo,
            "infer": infer,
        }
    )
