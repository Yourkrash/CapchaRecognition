from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn.functional as F
from pytorch_lightning import LightningModule
from torch import nn

from captcha_recognizer.data.labeling import Charset
from captcha_recognizer.models.crnn import Crnn, CrnnConfig
from captcha_recognizer.utils.metrics import character_error_rate


@dataclass(frozen=True)
class OptimConfig:
    lr: float = 1e-3
    weight_decay: float = 1e-4


class CaptchaLightningModule(LightningModule):
    def __init__(self, model_cfg: CrnnConfig, optim_cfg: OptimConfig, charset: Charset):
        super().__init__()
        self.save_hyperparameters(ignore=["charset"])

        self.charset = charset
        self.model = Crnn(model_cfg)
        self.ctc = nn.CTCLoss(blank=charset.blank_index, zero_infinity=True)
        self.optim_cfg = optim_cfg

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.model(images)

    def training_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor], batch_idx: int
    ):
        images, targets, target_lengths = batch
        logits = self(images)  # T,B,C
        log_probs = F.log_softmax(logits, dim=2)
        input_lengths = torch.full(
            size=(logits.shape[1],),
            fill_value=logits.shape[0],
            dtype=torch.long,
            device=logits.device,
        )
        loss = self.ctc(log_probs, targets, input_lengths, target_lengths)
        batch_size = images.size(0)
        self.log(
            "train/loss",
            loss,
            prog_bar=True,
            on_epoch=True,
            on_step=False,
            batch_size=batch_size,
        )
        return loss

    def validation_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor], batch_idx: int
    ):
        images, targets, target_lengths = batch
        logits = self(images)
        log_probs = F.log_softmax(logits, dim=2)
        input_lengths = torch.full(
            size=(logits.shape[1],),
            fill_value=logits.shape[0],
            dtype=torch.long,
            device=logits.device,
        )
        loss = self.ctc(log_probs, targets, input_lengths, target_lengths)

        preds = self._decode_greedy(logits.detach())
        targets_text = self._unflatten_targets(targets, target_lengths)

        cer = sum(
            character_error_rate(p, t) for p, t in zip(preds, targets_text)
        ) / len(preds)
        acc = sum(1 for p, t in zip(preds, targets_text) if p == t) / len(preds)

        batch_size = images.size(0)
        self.log(
            "val/loss",
            loss,
            prog_bar=True,
            on_epoch=True,
            on_step=False,
            batch_size=batch_size,
        )
        self.log(
            "val/cer",
            cer,
            prog_bar=True,
            on_epoch=True,
            on_step=False,
            batch_size=batch_size,
        )
        self.log(
            "val/acc",
            acc,
            prog_bar=True,
            on_epoch=True,
            on_step=False,
            batch_size=batch_size,
        )

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.optim_cfg.lr,
            weight_decay=self.optim_cfg.weight_decay,
        )
        return optimizer

    def _decode_greedy(self, logits: torch.Tensor) -> list[str]:
        # logits: T,B,C
        pred_ids = torch.argmax(logits, dim=2)  # T,B
        results: list[str] = []
        for b in range(pred_ids.shape[1]):
            seq = pred_ids[:, b].tolist()
            collapsed: list[int] = []
            prev = None
            for idx in seq:
                if idx == prev:
                    continue
                collapsed.append(idx)
                prev = idx
            text = self.charset.decode_indices(
                [i for i in collapsed if i != self.charset.blank_index]
            )
            results.append(text)
        return results

    def _unflatten_targets(
        self, targets: torch.Tensor, lengths: torch.Tensor
    ) -> list[str]:
        out: list[str] = []
        offset = 0
        for ln in lengths.tolist():
            seq = targets[offset : offset + ln].tolist()
            offset += ln
            out.append(self.charset.decode_indices(seq))
        return out
