"""LightningDataModule that serves one cross-validation fold."""

from typing import Optional

import torch
from omegaconf import DictConfig
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset, Subset

from project.cross_validation import Fold
from project.dataloader.dataset import build_dataset


class DataModule(LightningDataModule):
    def __init__(self, cfg: DictConfig, fold: Fold) -> None:
        super().__init__()
        self.cfg = cfg
        self.fold = fold

    def setup(self, stage: Optional[str] = None) -> None:
        train_dataset = build_dataset(self.cfg, train=True)
        eval_dataset = build_dataset(self.cfg, train=False)
        self.train_dataset = Subset(train_dataset, self.fold.train.tolist())
        self.val_dataset = Subset(eval_dataset, self.fold.val.tolist())
        self.test_dataset = Subset(eval_dataset, self.fold.test.tolist())

    def _loader(self, dataset: Dataset, train: bool = False) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=self.cfg.batch_size,
            num_workers=self.cfg.num_workers,
            persistent_workers=self.cfg.num_workers > 0,
            pin_memory=torch.cuda.is_available(),
            shuffle=train,
            # Only training may drop samples. Evaluation has to see all of them.
            drop_last=train and len(dataset) > self.cfg.batch_size,
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_dataset, train=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.val_dataset)

    def test_dataloader(self) -> DataLoader:
        return self._loader(self.test_dataset)

    def predict_dataloader(self) -> DataLoader:
        return self.test_dataloader()
