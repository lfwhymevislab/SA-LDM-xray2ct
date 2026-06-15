import argparse
import os
import shutil
from datetime import datetime

import numpy as np
import pytorch_lightning as pl
from omegaconf import OmegaConf
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint

from data.condition_dataset import get_condition_loaders
from ldm.util import instantiate_from_config

if not hasattr(np, "Inf"):
    np.Inf = np.inf


def get_parser():
    parser = argparse.ArgumentParser(description="Train condition latent diffusion.")
    parser.add_argument("--cfg_path", type=str, required=True, help="Path to the YAML config.")
    parser.add_argument("-s", "--seed", type=int, default=23, help="Random seed.")
    parser.add_argument("--max_steps", type=int, default=200000, help="Number of training steps.")
    parser.add_argument("--gpus", type=int, default=1, help="Number of GPUs. Use 0 for CPU dry-runs.")
    parser.add_argument("--accumulate_grad_batches", type=int, default=1)
    parser.add_argument("--every_n_train_steps", type=int, default=20000)
    parser.add_argument("--check_val_every_n_epoch", type=int, default=25)
    parser.add_argument("--log_dir", type=str, default="./logs/condition_diffusion")
    parser.add_argument("--exp_name", type=str, default=None)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    parser.add_argument("--dry_run", action="store_true", help="Build dataloaders/model and exit before training.")
    parser.add_argument("--skip_model", action="store_true", help="With --dry_run, only check dataloaders.")
    return parser.parse_args()


def setup_experiment_dir(cfg_path, log_dir, exp_name):
    if exp_name is None:
        exp_name = datetime.now().strftime("%Y%m%d_%H%M%S")

    experiment_dir = os.path.join(log_dir, exp_name)
    os.makedirs(os.path.join(experiment_dir, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(experiment_dir, "tensorboard_logs"), exist_ok=True)
    shutil.copy2(cfg_path, os.path.join(experiment_dir, os.path.basename(cfg_path)))
    return experiment_dir


def build_trainer(hparams, cfg, experiment_dir):
    callbacks = [
        ModelCheckpoint(
            dirpath=os.path.join(experiment_dir, "checkpoints"),
            filename="latest_checkpoint",
            monitor=cfg.model.params.monitor,
            save_top_k=3,
            mode="min",
        ),
        ModelCheckpoint(
            dirpath=os.path.join(experiment_dir, "checkpoints"),
            every_n_train_steps=hparams.every_n_train_steps,
            save_top_k=-1,
            filename="{epoch}-{step}",
        ),
        ModelCheckpoint(
            dirpath=os.path.join(experiment_dir, "checkpoints"),
            filename="last_epoch",
            every_n_epochs=10,
            save_top_k=1,
            save_last=True,
        ),
        LearningRateMonitor(logging_interval="epoch"),
    ]

    logger = pl.loggers.TensorBoardLogger(
        save_dir=experiment_dir,
        name=None,
        version="",
        default_hp_metric=False,
    )

    trainer_kwargs = {
        "gpus": hparams.gpus,
        "callbacks": callbacks,
        "max_steps": hparams.max_steps,
        "accumulate_grad_batches": hparams.accumulate_grad_batches,
        "logger": logger,
        "default_root_dir": experiment_dir,
        "check_val_every_n_epoch": hparams.check_val_every_n_epoch,
        "resume_from_checkpoint": hparams.resume_from_checkpoint,
    }
    if hparams.gpus > 1:
        trainer_kwargs["accelerator"] = "ddp"

    return pl.Trainer(**trainer_kwargs)


def describe_batch(batch):
    return {
        key: tuple(value.shape) if hasattr(value, "shape") else value
        for key, value in batch.items()
    }


def main():
    hparams = get_parser()
    cfg = OmegaConf.load(hparams.cfg_path)
    experiment_dir = setup_experiment_dir(hparams.cfg_path, hparams.log_dir, hparams.exp_name)

    pl.seed_everything(hparams.seed)
    train_loader, val_loader = get_condition_loaders(cfg.data)

    first_batch = next(iter(train_loader))
    print(f"Condition diffusion first batch: {describe_batch(first_batch)}")

    model = None
    if not hparams.skip_model:
        model = instantiate_from_config(cfg.model)
        model.learning_rate = cfg.model.base_learning_rate

    if hparams.dry_run:
        print("Dry run finished before trainer.fit().")
        return

    if model is None:
        raise ValueError("--skip_model can only be used together with --dry_run")

    trainer = build_trainer(hparams, cfg, experiment_dir)
    trainer.fit(model, train_loader, val_loader)


if __name__ == "__main__":
    main()
