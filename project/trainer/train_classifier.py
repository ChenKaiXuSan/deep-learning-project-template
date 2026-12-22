"""Train, validate and test process of a classifier."""

from typing import Any

import torch
import torch.nn.functional as F
from pytorch_lightning import LightningModule
from torchmetrics import MetricCollection
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassAUROC,
    MulticlassF1Score,
    MulticlassPrecision,
    MulticlassRecall,
)

from project.models import make_model


class ClassifierModule(LightningModule):
    def __init__(
        self,
        model: dict[str, Any],
        optimizer: dict[str, Any],
        num_classes: int,
        in_channels: int = 3,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.model = make_model(num_classes=num_classes, in_channels=in_channels, **model)

        # torchmetrics averages over classes by default, which turns accuracy into
        # balanced accuracy. "micro" is the usual share of correct samples.
        metrics = MetricCollection(
            {
                "acc": MulticlassAccuracy(num_classes, average="micro"),
                "precision": MulticlassPrecision(num_classes, average="macro"),
                "recall": MulticlassRecall(num_classes, average="macro"),
                "f1": MulticlassF1Score(num_classes, average="macro"),
                "auroc": MulticlassAUROC(num_classes, average="macro"),
            }
        )
        self.train_metrics = metrics.clone(prefix="train/")
        self.val_metrics = metrics.clone(prefix="val/")
        self.test_metrics = metrics.clone(prefix="test/")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def _step(self, batch: dict, stage: str) -> torch.Tensor:
        label = batch["label"]
        logits = self(batch["image"])
        loss = F.cross_entropy(logits, label)

        metrics = getattr(self, f"{stage}_metrics")
        metrics.update(logits.detach().softmax(dim=1), label)

        self.log(
            f"{stage}/loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=len(label),
        )
        # Computed over the whole epoch, not averaged over batches.
        self.log_dict(metrics, on_step=False, on_epoch=True, batch_size=len(label))
        return loss

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch: dict, batch_idx: int) -> None:
        self._step(batch, "val")

    def test_step(self, batch: dict, batch_idx: int) -> None:
        self._step(batch, "test")

    def predict_step(self, batch: dict, batch_idx: int) -> dict[str, torch.Tensor]:
        return {
            "index": batch["index"],
            "label": batch["label"],
            "prob": self(batch["image"]).softmax(dim=1),
        }

    def configure_optimizers(self) -> dict:
        optimizer = torch.optim.AdamW(self.parameters(), **self.hparams.optimizer)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.trainer.max_epochs
        )
        return {"optimizer": optimizer, "lr_scheduler": scheduler}
