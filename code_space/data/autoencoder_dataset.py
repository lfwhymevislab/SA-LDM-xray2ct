from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def _require_sitk():
    try:
        import SimpleITK as sitk
    except ImportError as exc:
        raise ImportError(
            "SimpleITK is required to read .nii.gz volumes for AE training. "
            "Install SimpleITK in the runtime environment."
        ) from exc
    return sitk


def read_case_names(txt_file_path):
    path = Path(txt_file_path)
    with path.open("r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def sitk_load(path, uint8=True, spacing_unit="mm"):
    sitk = _require_sitk()
    itk_img = sitk.ReadImage(str(path))
    spacing = np.array(itk_img.GetSpacing(), dtype=np.float32)
    if spacing_unit == "m":
        spacing *= 1000.0
    elif spacing_unit != "mm":
        raise ValueError(f"Unsupported spacing unit: {spacing_unit}")

    image = sitk.GetArrayFromImage(itk_img).transpose(2, 1, 0).astype(np.float32)
    if uint8:
        image /= 255.0
    return image, spacing


def sitk_save(path, image, spacing=None, uint8=False):
    sitk = _require_sitk()
    image = np.asarray(image, dtype=np.float32).transpose(2, 1, 0)
    if uint8:
        image = np.clip(image, 0.0, 1.0)
        image = (image * 255.0).astype(np.uint8)

    out = sitk.GetImageFromArray(image)
    if spacing is not None:
        out.SetSpacing(np.asarray(spacing, dtype=np.float64))
    sitk.WriteImage(out, str(path))


class AutoencoderVolumeDataset(Dataset):
    def __init__(self, root_data, file_names, trans_ct=False, volume_loader=None):
        self.root_data = Path(root_data)
        self.file_names = list(file_names)
        self.trans_ct = trans_ct
        self.volume_loader = volume_loader or sitk_load

    def __len__(self):
        return len(self.file_names)

    def __getitem__(self, index):
        name = self.file_names[index]
        image_path = self.root_data / "images" / f"{name}.nii.gz"
        image, _ = self.volume_loader(image_path)

        if self.trans_ct:
            image = image.transpose(2, 1, 0)

        image = image.astype(np.float32)
        image = image * 2.0 - 1.0
        image = np.expand_dims(image, axis=0)

        return {
            "filename": name,
            "image": torch.from_numpy(np.ascontiguousarray(image)),
        }


def get_ae_loaders(config):
    train_names = read_case_names(config["train_files_name"])
    test_names = read_case_names(config["test_files_name"])
    trans_ct = bool(config.get("trans_pose_ct", False))

    train_ds = AutoencoderVolumeDataset(
        root_data=config["root_data"],
        file_names=train_names,
        trans_ct=trans_ct,
    )
    test_ds = AutoencoderVolumeDataset(
        root_data=config["root_data"],
        file_names=test_names,
        trans_ct=trans_ct,
    )

    print(f"Dataset all training: number of data: {len(train_ds)}")
    print(f"Dataset all validation: number of data: {len(test_ds)}")

    train_loader = DataLoader(
        train_ds,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=config.get("num_workers", 0),
        pin_memory=config.get("pin_memory", False),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=config.get("pin_memory", False),
    )

    return train_loader, test_loader


LIDCAEVolumeDataset = AutoencoderVolumeDataset
