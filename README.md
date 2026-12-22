# Deep Learning Project Template

[![CI testing](https://github.com/ChenKaiXuSan/deep-learning-project-template/actions/workflows/ci-testing.yml/badge.svg?branch=master)](https://github.com/ChenKaiXuSan/deep-learning-project-template/actions/workflows/ci-testing.yml)

A starting point for deep learning research projects, built on [PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/) and [Hydra](https://hydra.cc/). It runs out of the box on a small synthetic dataset, so you can check that everything works before you add your own data and model.

What it gives you:

- **K-fold cross-validation** with separate train, validation and test splits. Samples of the same subject or video never end up in two splits.
- **One config file** for every setting, with command-line overrides and parameter sweeps.
- **Saved results** for every run: the config, best checkpoints, TensorBoard logs, per-sample predictions, and a table with the mean and standard deviation over the folds.
- **Resuming** of interrupted runs, without repeating finished folds.
- **Tests and CI** that train a small model from start to finish.

## Quick start

Python 3.10 or later is required.

```bash
git clone https://github.com/ChenKaiXuSan/deep-learning-project-template.git
cd deep-learning-project-template

# option 1: conda
conda env create -f environment.yml
conda activate my_project_env

# option 2: pip, inside a virtual environment
pip install -r requirements-dev.txt

# then, for both options
pip install -e .
```

If you need a specific CUDA version, install `torch` and `torchvision` first with the command from the [PyTorch website](https://pytorch.org/get-started/locally/).

Train on the synthetic dataset. This also works without a GPU:

```bash
python -m project.main
```

Run it from the repository root, and as a module (`python -m project.main`, not `python project/main.py`).

## Usage

Any value in [`configs/config.yaml`](configs/config.yaml) can be changed from the command line:

```bash
# another model, more epochs
python -m project.main experiment=resnet18 model.name=resnet18 train.max_epochs=50

# only fold 0, on GPU 1, with mixed precision
python -m project.main train.fold=0 "train.devices=[1]" train.precision=16-mixed

# try several learning rates, one after another
python -m project.main -m experiment=lr_sweep optimizer.lr=0.001,0.01

# quick check: one batch per stage
python -m project.main train.fast_dev_run=true train.fold=0
```

### Resume an interrupted run

```bash
python -m project.main train.resume=logs/baseline/2026-01-01_12-00-00
```

Finished folds are skipped, and the interrupted fold continues from its last completed epoch. The settings are read from the original run, so you don't need to repeat them. Only `train.accelerator`, `train.devices` and `data.num_workers` can be changed.

Keep the run folder where it was created, because the checkpoints store its path. New results go into that folder, while the console log of the resumed session is saved in a new one. The data order differs after resuming, so the numbers will not match an uninterrupted run exactly.

### Settings

These are the ones you will change most often:

| Key | Default | Meaning |
| --- | --- | --- |
| `experiment` | `baseline` | Name used in the output path |
| `data.name` | `dummy` | Dataset to use |
| `model.name` | `simple_cnn` | `simple_cnn`, or a torchvision ResNet such as `resnet18` |
| `train.num_folds` | `5` | Number of folds |
| `train.fold` | `null` | Run a single fold, or all of them with `null` |
| `train.resume` | `null` | Folder of an interrupted run to continue |
| `train.monitor` | `val/loss` | Metric that picks the best checkpoint. Set `train.monitor_mode=max` for scores such as `val/f1` |
| `train.devices` | `1` | Number of devices, or a list of GPU ids |

### Outputs

```txt
logs/<experiment>/<time>/
├── .hydra/config.yaml        <- The exact config of this run
├── main.log
├── summary.csv               <- Test metrics of every fold, with mean and std
└── fold_0/
    ├── checkpoints/          <- best.ckpt for testing, last.ckpt for resuming
    ├── metrics.json          <- Written when the fold is finished
    ├── predictions.csv       <- index, label, pred and class probabilities
    └── tensorboard/
```

A sweep adds one numbered folder per job below `<time>`. To view the training curves:

```bash
tensorboard --logdir logs
```

## Project structure

```txt
├── configs/config.yaml          <- All settings
├── project
│   ├── main.py                  <- Entry point, runs the folds
│   ├── cross_validation.py      <- Train/val/test split of every fold
│   ├── dataloader
│   │   ├── dataset.py           <- Add your dataset here
│   │   └── data_module.py       <- DataLoaders of one fold
│   ├── models/make_model.py     <- Add your model here
│   ├── trainer
│   │   └── train_classifier.py  <- Loss, metrics and optimizer
│   └── utils/results.py         <- Saves predictions and the summary
├── tests/test_pipeline.py
├── environment.yml              <- Conda environment
├── requirements.txt             <- Packages needed to run
└── requirements-dev.txt         <- The above, plus pytest and ruff
```

## Adapt it to your project

1. **Data.** Write a `Dataset` in `project/dataloader/dataset.py` and return it from `build_dataset()`. It needs:
   - `labels`: the class index of every sample
   - `groups`: the subject or video id of every sample, or `None` if the samples are independent
   - `__getitem__`, returning `{"image": Tensor, "label": int, "index": int}`

   Then set `data.name` and `data.num_classes` in the config.
2. **Model.** Add your network to `make_model()` in `project/models/make_model.py`. It takes a batch of images and returns logits of shape `(batch, num_classes)`.
3. **Training.** For another loss, metric or optimizer, edit `project/trainer/train_classifier.py`. For a task other than classification, add a new `LightningModule` next to it and use it in `project/main.py`.
4. **Project info.** Update `project/__init__.py`, the package name in `setup.py`, the environment name in `environment.yml`, and this README.

The import name `project` is the same in every repository made from this template, so give each one its own environment.

## How the folds work

With `num_folds=5`, each fold holds out about 20% of the data as the test set. The rest is split again into about 60% training and 20% validation data. Early stopping and checkpoint selection use only the validation set, and every sample is tested exactly once over the five folds.

If `groups` is set, whole groups are assigned to one split. Use it whenever several samples come from the same person or recording. Otherwise the test score will look better than it really is.

## Development

```bash
pytest          # run the tests
ruff check .    # lint
ruff format .   # format
```

## Citation

If you use this code, please cite:

```bibtex
@article{YourName,
  title   = {Your Title},
  author  = {Your Team},
  journal = {Location},
  year    = {Year}
}
```

## License

Released under the [Apache License 2.0](LICENSE). Based on the [Lightning deep-learning-project-template](https://github.com/Lightning-AI/deep-learning-project-template).
