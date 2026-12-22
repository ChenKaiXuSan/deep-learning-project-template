"""Datasets. Replace DummyDataset with your own data here.

A dataset needs three things:

- ``labels``: the class index of every sample, used to stratify the folds.
- ``groups``: the group id of every sample (subject, video, ...), or None.
- ``__getitem__`` returning ``{"image": Tensor, "label": int, "index": int}``.
"""

import math

import torch
from omegaconf import DictConfig
from torch.utils.data import Dataset


class DummyDataset(Dataset):
    """Noisy stripe images whose stripe frequency depends on the class.

    It needs no download and is easy to learn, so it shows whether the whole
    pipeline works.
    """

    def __init__(
        self,
        num_classes: int = 3,
        in_channels: int = 3,
        img_size: int = 32,
        num_groups: int = 60,
        samples_per_group: int = 4,
    ) -> None:
        self.shape = (in_channels, img_size, img_size)
        self.groups = [g for g in range(num_groups) for _ in range(samples_per_group)]
        self.labels = [g % num_classes for g in self.groups]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict:
        label = self.labels[index]
        generator = torch.Generator().manual_seed(index)
        phase = torch.linspace(0, 2 * math.pi * (label + 1), self.shape[-1])
        image = torch.sin(phase) + 0.5 * torch.randn(self.shape, generator=generator)
        return {"image": image, "label": label, "index": index}


def build_dataset(cfg: DictConfig, train: bool) -> Dataset:
    """Build the full dataset, before it is split into folds.

    Args:
        cfg: the ``data`` section of the config.
        train: True for the training split. Use it to turn on augmentation.
    """
    if cfg.name == "dummy":
        return DummyDataset(
            num_classes=cfg.num_classes,
            in_channels=cfg.in_channels,
            img_size=cfg.img_size,
            num_groups=cfg.num_groups,
            samples_per_group=cfg.samples_per_group,
        )
    # TODO: add your own dataset here
    raise ValueError(f"unknown dataset: {cfg.name}")
