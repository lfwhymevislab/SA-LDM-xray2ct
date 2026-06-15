# SA-LDM Training Code

This directory contains the training code released for **SA-LDM**, a spatial attribute-aware latent diffusion framework for reconstructing 3D CT volumes from biplanar X-ray projections.

The training pipeline is organized into two main stages:

1. Train a 3D VQ autoencoder to compress CT volumes into a latent representation.
2. Train a conditional latent diffusion model that reconstructs CT latents from X-ray conditions and geometry-aware view features.

## Main Files

```text
train_ae.py                         # stage-1 autoencoder training
train_condition_diffusion.py        # conditional latent diffusion training
configs/autoencoder_vq_32x32x32_8_8192_dwt.yaml
configs/condition_diffusion.yaml
data/                               # datasets and geometry utilities
ldm/                                # model, diffusion, loss, and fusion modules
files_name/                         # train/test case lists
geo_config/                         # projection geometry configuration
pre_spatial_view/                   # precomputed geometry-aware view features
```

## Basic Training Workflow

Before training, prepare the dataset paths and case lists in the corresponding YAML config files. The autoencoder stage uses CT volumes, while the diffusion stage uses CT volumes, X-ray projections, and precomputed spatial view features.

The recommended workflow is:

1. Configure the dataset path and training split files.
2. Train the autoencoder.
3. Prepare or generate the geometry-aware view feature file.
4. Train the conditional latent diffusion model.

## Train the Autoencoder

Run from the `code_space` directory:

```bash
python train_ae.py \
  --cfg_path configs/autoencoder_vq_32x32x32_8_8192_dwt.yaml \
  --gpus 1 \
  --max_steps 200000 \
  --exp_name lidc_ae_dwt
```

Common options:

```text
--cfg_path                  path to the autoencoder config
--gpus                      number of GPUs
--max_steps                 total training steps
--exp_name                  experiment name
--resume_from_checkpoint    resume from a checkpoint
```

Training logs and checkpoints are saved under:

```text
logs/autoencoder/<exp_name>/
```

## Prepare View Features

Before diffusion training, generate the geometry-aware view feature file if it is not already available:

```bash
python data/build_view_feature.py \
  --geo-config geo_config/lidc_config_low_res.yaml \
  --out-npy pre_spatial_view/lidc_view_feature.npy \
  --out-json pre_spatial_view/lidc_view_feature_meta.json
```

The diffusion config should point to the generated `.npy` file.

## Train the Conditional Diffusion Model

Run from the `code_space` directory:

```bash
python train_condition_diffusion.py \
  --cfg_path configs/condition_diffusion.yaml \
  --gpus 1 \
  --max_steps 200000 \
  --exp_name condition_diffusion
```

Common options:

```text
--cfg_path                  path to the diffusion config
--gpus                      number of GPUs
--max_steps                 total training steps
--exp_name                  experiment name
--resume_from_checkpoint    resume from a checkpoint
--dry_run                   check data/model construction before training
--skip_model                with --dry_run, only check dataloaders
```

Training logs and checkpoints are saved under:

```text
logs/condition_diffusion/<exp_name>/
```

