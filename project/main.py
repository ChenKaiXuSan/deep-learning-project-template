"""Entry point: K-fold cross-validation driven by Hydra.

Run it as a module from the repository root:

    python -m project.main
"""

import logging
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
    RichModelSummary,
)
from pytorch_lightning.loggers import TensorBoardLogger

from project.cross_validation import Fold, make_folds
from project.dataloader import DataModule, build_dataset
from project.trainer import ClassifierModule
from project.utils import save_predictions, save_summary

logger = logging.getLogger(__name__)


def train_fold(cfg: DictConfig, fold: Fold, output_dir: Path) -> dict[str, float]:
    """Train on one fold and return the test metrics of the best checkpoint."""
    seed_everything(cfg.seed, workers=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    data_module = DataModule(cfg.data, fold)
    module = ClassifierModule(
        model=OmegaConf.to_container(cfg.model, resolve=True),
        optimizer=OmegaConf.to_container(cfg.optimizer, resolve=True),
        num_classes=cfg.data.num_classes,
        in_channels=cfg.data.in_channels,
    )

    monitor = {"monitor": cfg.train.monitor, "mode": cfg.train.monitor_mode}
    trainer = Trainer(
        accelerator=cfg.train.accelerator,
        devices=cfg.train.devices,
        precision=cfg.train.precision,
        max_epochs=cfg.train.max_epochs,
        fast_dev_run=cfg.train.fast_dev_run,
        log_every_n_steps=10,
        logger=TensorBoardLogger(save_dir=output_dir, name="", version="tensorboard"),
        callbacks=[
            ModelCheckpoint(dirpath=output_dir / "checkpoints", filename="best", **monitor),
            EarlyStopping(patience=cfg.train.patience, **monitor),
            LearningRateMonitor(logging_interval="epoch"),
            RichModelSummary(max_depth=2),
        ],
    )

    trainer.fit(module, datamodule=data_module)

    # fast_dev_run writes no checkpoint, so it tests the current weights.
    ckpt_path = None if cfg.train.fast_dev_run else "best"
    metrics = trainer.test(module, datamodule=data_module, ckpt_path=ckpt_path)[0]
    outputs = trainer.predict(module, datamodule=data_module, ckpt_path=ckpt_path)
    save_predictions(outputs, output_dir / "predictions.csv")
    return metrics


def run(cfg: DictConfig, output_dir: Path) -> dict[str, tuple[float, float]]:
    """Run the selected folds and return the mean and std of each test metric."""
    dataset = build_dataset(cfg.data, train=False)
    folds = make_folds(dataset.labels, dataset.groups, cfg.train.num_folds, cfg.seed)
    selected = range(len(folds)) if cfg.train.fold is None else [cfg.train.fold]

    results = {}
    for i in selected:
        fold = folds[i]
        logger.info(
            "fold %d: %d train, %d val, %d test", i, len(fold.train), len(fold.val), len(fold.test)
        )
        results[i] = train_fold(cfg, fold, output_dir / f"fold_{i}")

    summary = save_summary(results, output_dir / "summary.csv")
    for name, (mean, std) in summary.items():
        logger.info("%s: %.4f ± %.4f", name, mean, std)
    logger.info("results saved to %s", output_dir)
    return summary


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    run(cfg, Path(HydraConfig.get().runtime.output_dir))


if __name__ == "__main__":
    main()
