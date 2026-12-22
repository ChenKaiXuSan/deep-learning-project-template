import csv
from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from project.cross_validation import make_folds
from project.dataloader import DataModule, build_dataset
from project.main import load_resumed_config, run
from project.models import make_model
from project.trainer import ClassifierModule

CONFIG_DIR = str(Path(__file__).parents[1] / "configs")


def load_config(*overrides: str):
    with initialize_config_dir(CONFIG_DIR, version_base=None):
        return compose("config", ["data.num_workers=0", "train.accelerator=cpu", *overrides])


@pytest.mark.parametrize("num_folds", [2, 5])
@pytest.mark.parametrize("use_groups", [True, False])
def test_folds_do_not_overlap(num_folds, use_groups):
    dataset = build_dataset(load_config().data, train=False)
    groups = np.array(dataset.groups if use_groups else range(len(dataset)))
    folds = make_folds(dataset.labels, groups if use_groups else None, num_folds)

    assert len(folds) == num_folds
    for fold in folds:
        assert sorted(np.concatenate(fold)) == list(range(len(dataset)))
        train, val, test = (set(groups[split]) for split in fold)
        assert not (train & val or train & test or val & test)
    # every sample is tested exactly once
    assert sorted(np.concatenate([f.test for f in folds])) == list(range(len(dataset)))


def test_evaluation_keeps_every_sample():
    cfg = load_config("data.batch_size=7")
    dataset = build_dataset(cfg.data, train=False)
    fold = make_folds(dataset.labels, dataset.groups)[0]
    data_module = DataModule(cfg.data, fold)
    data_module.setup()
    seen = torch.cat([batch["index"] for batch in data_module.test_dataloader()])
    assert sorted(seen.tolist()) == sorted(fold.test.tolist())


@pytest.mark.parametrize("name", ["simple_cnn", "resnet18"])
@pytest.mark.parametrize("in_channels", [1, 3])
def test_model_output_shape(name, in_channels):
    model = make_model(name, num_classes=4, in_channels=in_channels)
    assert model(torch.randn(2, in_channels, 32, 32)).shape == (2, 4)


def test_unknown_names_are_rejected():
    with pytest.raises(ValueError):
        make_model("nope", num_classes=2)
    with pytest.raises(ValueError):
        build_dataset(load_config("data.name=nope").data, train=True)


def test_training_learns_and_saves_results(tmp_path):
    cfg = load_config("train.num_folds=3", "train.max_epochs=5", "optimizer.lr=0.01")
    summary = run(cfg, tmp_path)

    assert summary["test/acc"][0] > 0.8  # chance level is 0.33
    rows = 0
    for i in range(3):
        assert (tmp_path / f"fold_{i}" / "checkpoints" / "best.ckpt").exists()
        with open(tmp_path / f"fold_{i}" / "predictions.csv") as file:
            rows += len(list(csv.DictReader(file)))
    assert rows == cfg.data.num_groups * cfg.data.samples_per_group
    with open(tmp_path / "summary.csv") as file:
        assert [row["fold"] for row in csv.DictReader(file)] == ["0", "1", "2", "mean", "std"]


def test_fast_dev_run_on_a_single_fold(tmp_path):
    run(load_config("train.fast_dev_run=true", "train.fold=1"), tmp_path)
    assert [p.name for p in tmp_path.glob("fold_*")] == ["fold_1"]


def test_resume_continues_an_interrupted_run(tmp_path, monkeypatch):
    # The metric gets worse after the first epoch, so the best epoch is not the last one.
    cfg = load_config(
        "train.num_folds=2", "train.max_epochs=5", "train.monitor=lr", "train.monitor_mode=max"
    )
    epochs, best_scores = [], []
    crash = True

    def on_train_epoch_start(module):
        epochs.append(module.current_epoch)
        best_scores.append(module.trainer.checkpoint_callback.best_model_score)
        if crash and len(epochs) == 5 + 3 + 1:  # all of fold 0, three epochs of fold 1
            raise RuntimeError("interrupted")

    def on_validation_epoch_end(module):
        module.log("lr", module.trainer.optimizers[0].param_groups[0]["lr"])

    monkeypatch.setattr(ClassifierModule, "on_train_epoch_start", on_train_epoch_start)
    monkeypatch.setattr(ClassifierModule, "on_validation_epoch_end", on_validation_epoch_end)

    with pytest.raises(RuntimeError, match="interrupted"):
        run(cfg, tmp_path)
    assert not (tmp_path / "fold_1" / "metrics.json").exists()
    best_before = torch.load(tmp_path / "fold_1" / "checkpoints" / "best.ckpt")["epoch"]

    crash = False
    epochs.clear()
    best_scores.clear()
    run(cfg, tmp_path)

    assert epochs == [3, 4]  # fold 0 is skipped, fold 1 continues
    assert best_scores[0] is not None
    assert torch.load(tmp_path / "fold_1" / "checkpoints" / "best.ckpt")["epoch"] == best_before
    assert torch.load(tmp_path / "fold_1" / "checkpoints" / "last.ckpt")["epoch"] == 4
    assert (tmp_path / "summary.csv").exists()


def test_resume_uses_the_saved_config(tmp_path):
    (tmp_path / ".hydra").mkdir()
    OmegaConf.save(load_config("model.name=resnet18"), tmp_path / ".hydra" / "config.yaml")

    overrides = [f"train.resume={tmp_path}", "data.num_workers=3"]
    cfg = load_resumed_config(load_config(*overrides), overrides)
    assert cfg.model.name == "resnet18"
    assert cfg.data.num_workers == 3

    with pytest.raises(ValueError, match="optimizer.lr"):
        load_resumed_config(load_config(*overrides), [*overrides, "optimizer.lr=1"])
