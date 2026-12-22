"""Entry point: K-fold cross-validation driven by Hydra.

Run it as a module from the repository root:

    python -m project.main
"""

import json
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

# The only settings that may change on resume. Anything else would mix folds that
# were trained with different settings in one summary.
RESUME_OVERRIDES = {"train.resume", "train.accelerator", "train.devices", "data.num_workers"}


def train_fold(cfg: DictConfig, fold: Fold, output_dir: Path) -> dict[str, float]:
    """Train on one fold and return the test metrics of the best checkpoint.

    A finished fold is not trained again, and an interrupted one continues from its
    last epoch.
    """
    metrics_path = output_dir / "metrics.json"
    if metrics_path.exists():
        logger.info("%s is already finished, skipping it", output_dir)
        return json.loads(metrics_path.read_text())

    seed_everything(cfg.seed, workers=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    data_module = DataModule(cfg.data, fold)
    module = ClassifierModule(
        model=OmegaConf.to_container(cfg.model, resolve=True),
        optimizer=OmegaConf.to_container(cfg.optimizer, resolve=True),
        num_classes=cfg.data.num_classes,
        in_channels=cfg.data.in_channels,
    )

    checkpoint_dir = output_dir / "checkpoints"
    monitor = {"monitor": cfg.train.monitor, "mode": cfg.train.monitor_mode}
    best_checkpoint = ModelCheckpoint(
        dirpath=checkpoint_dir, filename="best", enable_version_counter=False, **monitor
    )
    trainer = Trainer(
        accelerator=cfg.train.accelerator,
        devices=cfg.train.devices,
        precision=cfg.train.precision,
        max_epochs=cfg.train.max_epochs,
        fast_dev_run=cfg.train.fast_dev_run,
        log_every_n_steps=10,
        logger=TensorBoardLogger(save_dir=output_dir, name="", version="tensorboard"),
        callbacks=[
            best_checkpoint,
            # Saved after every epoch for resuming. ModelCheckpoint(save_last=True) is not
            # enough, because it only saves when the monitored metric improves.
            ModelCheckpoint(dirpath=checkpoint_dir, filename="last", enable_version_counter=False),
            EarlyStopping(patience=cfg.train.patience, **monitor),
            LearningRateMonitor(logging_interval="epoch"),
            RichModelSummary(max_depth=2),
        ],
    )

    last_ckpt = checkpoint_dir / "last.ckpt"
    if last_ckpt.exists():
        logger.info("resuming from %s", last_ckpt)
    trainer.fit(module, datamodule=data_module, ckpt_path=last_ckpt if last_ckpt.exists() else None)

    # fast_dev_run writes no checkpoint, so it tests the current weights.
    ckpt_path = None if cfg.train.fast_dev_run else best_checkpoint.best_model_path
    metrics = trainer.test(module, datamodule=data_module, ckpt_path=ckpt_path)[0]
    outputs = trainer.predict(module, datamodule=data_module, ckpt_path=ckpt_path)
    save_predictions(outputs, output_dir / "predictions.csv")
    # Written last, because this file marks the fold as finished.
    metrics_path.write_text(json.dumps(metrics, indent=2))
    return metrics


def load_resumed_config(cfg: DictConfig, overrides: list[str]) -> DictConfig:
    """Return the saved config of the run in ``cfg.train.resume``.

    Args:
        cfg: the config of the current command.
        overrides: the command-line overrides of the current command.
    """
    path = Path(cfg.train.resume) / ".hydra" / "config.yaml"
    if not path.exists():
        raise FileNotFoundError(f"cannot resume, {path} does not exist")

    saved = OmegaConf.load(path)
    for key in (override.split("=")[0] for override in overrides):
        if key not in RESUME_OVERRIDES:
            raise ValueError(f"{key} cannot be changed when resuming a run")
        OmegaConf.update(saved, key, OmegaConf.select(cfg, key))
    return saved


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
    hydra_cfg = HydraConfig.get()
    output_dir = Path(hydra_cfg.runtime.output_dir)
    if cfg.train.resume is not None:
        # Lightning restores the best score only if the checkpoint path is unchanged.
        output_dir = Path(cfg.train.resume).resolve()
        cfg = load_resumed_config(cfg, list(hydra_cfg.overrides.task))
    run(cfg, output_dir)


if __name__ == "__main__":
    main()
