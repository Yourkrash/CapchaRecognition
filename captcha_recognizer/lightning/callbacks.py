from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
from pytorch_lightning import Callback, Trainer
from pytorch_lightning.loggers import MLFlowLogger

from captcha_recognizer.utils.git import get_git_commit_id


@dataclass
class History:
    train_loss: List[float]
    val_loss: List[float]
    val_cer: List[float]
    val_acc: List[float]

    def __init__(self) -> None:
        self.train_loss = []
        self.val_loss = []
        self.val_cer = []
        self.val_acc = []


class MlflowAndPlotsCallback(Callback):
    def __init__(self, plots_dir: Path) -> None:
        super().__init__()
        self.plots_dir = plots_dir
        self.history = History()

    def on_fit_start(self, trainer: Trainer, pl_module) -> None:
        self.plots_dir.mkdir(parents=True, exist_ok=True)

        # log git commit id as a tag (if mlflow logger is used)
        commit_id = get_git_commit_id()
        if commit_id is None:
            return
        for logger in trainer.loggers:
            if isinstance(logger, MLFlowLogger):
                try:
                    logger.experiment.set_tag(logger.run_id, "git_commit", commit_id)
                except Exception:
                    pass

    def on_validation_epoch_end(self, trainer: Trainer, pl_module) -> None:
        metrics = trainer.callback_metrics
        self._append(metrics, "train/loss", self.history.train_loss)
        self._append(metrics, "val/loss", self.history.val_loss)
        self._append(metrics, "val/cer", self.history.val_cer)
        self._append(metrics, "val/acc", self.history.val_acc)

    def on_fit_end(self, trainer: Trainer, pl_module) -> None:
        # 3 required plots: loss, cer, acc
        self._plot_line(
            self.history.train_loss, "Train loss", self.plots_dir / "train_loss.png"
        )
        self._plot_line(
            self.history.val_loss, "Val loss", self.plots_dir / "val_loss.png"
        )
        self._plot_line(self.history.val_cer, "Val CER", self.plots_dir / "val_cer.png")
        self._plot_line(
            self.history.val_acc, "Val accuracy", self.plots_dir / "val_acc.png"
        )

        # log as artifacts (if mlflow)
        for logger in trainer.loggers:
            if isinstance(logger, MLFlowLogger):
                for p in self.plots_dir.glob("*.png"):
                    try:
                        logger.experiment.log_artifact(
                            logger.run_id, p.as_posix(), artifact_path="plots"
                        )
                    except Exception:
                        pass

    @staticmethod
    def _append(metrics: Dict, key: str, arr: List[float]) -> None:
        if key not in metrics:
            return
        val = metrics[key]
        try:
            arr.append(float(val.detach().cpu().item()))
        except Exception:
            try:
                arr.append(float(val))
            except Exception:
                return

    @staticmethod
    def _plot_line(values: List[float], title: str, path: Path) -> None:
        if not values:
            return
        plt.figure()
        plt.plot(range(1, len(values) + 1), values)
        plt.title(title)
        plt.xlabel("epoch")
        plt.ylabel(title)
        plt.tight_layout()
        plt.savefig(path)
        plt.close()
