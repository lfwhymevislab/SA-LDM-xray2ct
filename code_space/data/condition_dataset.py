from copy import deepcopy
from pathlib import Path
import pickle

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
import yaml

from data.autoencoder_dataset import sitk_load
from data.geometry import Geometry


PATH_DICT = {
    "image": "images/{}.nii.gz",
    "projs": "projections/{}.pickle",
    "projs_vis": "projections_vis/{}.png",
    "blocks_vals": "blocks/{}_block-{}.npy",
    "blocks_coords": "blocks/blocks_coords.npy",
}


def read_case_names(txt_file_path):
    path = Path(txt_file_path)
    with path.open("r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def load_projection_pickle(path):
    with Path(path).open("rb") as f:
        return pickle.load(f)


class ConditionVolumeDataset(Dataset):
    def __init__(
        self,
        root_data,
        file_names,
        path_dict=PATH_DICT,
        geo_config_path=None,
        trans_ct=False,
        view_feature_path=None,
        view_feature_mmap=True,
        verify_angles_once=False,
        volume_loader=None,
        projection_loader=None,
    ):
        super().__init__()
        self.file_names = list(file_names)
        self.data_root = Path(root_data)
        self.trans_ct = trans_ct
        self.volume_loader = volume_loader or sitk_load
        self.projection_loader = projection_loader or load_projection_pickle

        self._path_dict = deepcopy(path_dict)
        for key, value in self._path_dict.items():
            self._path_dict[key] = self.data_root / value

        if geo_config_path is None or not Path(geo_config_path).is_file():
            raise FileNotFoundError(f"geo_config_path not found: {geo_config_path}")
        with Path(geo_config_path).open("r", encoding="utf-8") as f:
            geo_config = yaml.safe_load(f)

        projector_config = geo_config["projector"]
        self.low_res_geo = Geometry(projector_config)
        self.low_res_points = self.create_low_res_space(projector_config["nVoxel"])

        if view_feature_path is None or not Path(view_feature_path).is_file():
            raise FileNotFoundError(f"view_feature_path not found: {view_feature_path}")
        vf_np = np.load(view_feature_path, mmap_mode="r" if view_feature_mmap else None)
        if vf_np.ndim != 3:
            raise ValueError(f"view_feature must have shape [V,N,C], got {vf_np.shape}")

        self.view_feature_tensor = torch.from_numpy(np.array(vf_np, dtype=np.float32, copy=True))
        self.num_views, num_points, self.view_feature_channels = self.view_feature_tensor.shape

        expected_points = int(np.prod(projector_config["nVoxel"]))
        if num_points != expected_points:
            raise ValueError(
                f"view_feature N={num_points} does not match nVoxel points={expected_points}"
            )

        if verify_angles_once and self.file_names:
            self._verify_view_feature_angles(self.file_names[0])

    def __len__(self):
        return len(self.file_names)

    def __getitem__(self, index):
        name = self.file_names[index]
        image = self.load_ct(name)
        projs, angles = self.sample_projections(name, n_view=self.num_views)
        proj_points = self.project_points(self.low_res_points, angles)

        return {
            "filename": name,
            "image": image,
            "xray": projs,
            "proj_points": proj_points,
            "coords": self.coords_for_network(),
            "view_feature": self.view_feature_tensor,
        }

    def create_low_res_space(self, low_res):
        x, y, z = np.meshgrid(
            np.arange(low_res[0]),
            np.arange(low_res[1]),
            np.arange(low_res[2]),
            indexing="ij",
        )
        coords = np.stack([x.flatten(), y.flatten(), z.flatten()], axis=1).astype(np.float32)
        coords /= np.array(low_res, dtype=np.float32) - 1.0
        return coords

    def load_ct(self, name):
        image_path = Path(str(self._path_dict["image"]).format(name))
        image, _ = self.volume_loader(image_path)
        if self.trans_ct:
            image = image.transpose(2, 1, 0)
        image = image.astype(np.float32) * 2.0 - 1.0
        image = np.expand_dims(image, axis=0)
        return torch.from_numpy(np.ascontiguousarray(image))

    def sample_projections(self, name, n_view=None):
        projection_path = Path(str(self._path_dict["projs"]).format(name))
        data = self.projection_loader(projection_path)
        projs = data["projs"].astype(np.float32) / 255.0
        angles = data["angles"].astype(np.float32)

        if n_view is None:
            n_view = self.num_views
        indices = np.linspace(0, len(projs), n_view, endpoint=False).astype(int)

        projs = projs[indices][:, None, ...]
        projs = projs * 2.0 - 1.0
        return torch.from_numpy(np.ascontiguousarray(projs)), angles[indices]

    def project_points(self, points, angles):
        pts_2d = [self.low_res_geo.project(points, float(angle)) for angle in angles]
        return torch.from_numpy(np.stack(pts_2d, axis=0).astype(np.float32))

    def coords_for_network(self):
        points = self.low_res_points.copy()
        points[:, :2] -= 0.5
        points[:, 2] = 0.5 - points[:, 2]
        points *= 2.0
        return torch.from_numpy(points.astype(np.float32))

    def _read_angles_from_projection(self, name):
        projection_path = Path(str(self._path_dict["projs"]).format(name))
        data = self.projection_loader(projection_path)
        angles = data["angles"].astype(np.float32)
        indices = np.linspace(0, len(angles), self.num_views, endpoint=False).astype(int)
        return angles[indices]

    def _verify_view_feature_angles(self, name):
        if self.view_feature_channels < 5:
            return
        angles = self._read_angles_from_projection(name)
        cos_expected = torch.cos(torch.tensor(angles, dtype=torch.float32))
        sin_expected = torch.sin(torch.tensor(angles, dtype=torch.float32))
        cos_feature = self.view_feature_tensor[:, 0, 3]
        sin_feature = self.view_feature_tensor[:, 0, 4]
        if not (
            torch.allclose(cos_expected, cos_feature, atol=1e-3)
            and torch.allclose(sin_expected, sin_feature, atol=1e-3)
        ):
            raise ValueError("view_feature angle channels do not match projection angles")


def get_condition_loaders(config):
    train_files = read_case_names(config["train_files_name"])
    test_files = read_case_names(config["test_files_name"])

    common_kwargs = {
        "root_data": config["root_data"],
        "path_dict": PATH_DICT,
        "geo_config_path": config["geo_config"],
        "trans_ct": config.get("trans_pose_ct", False),
        "view_feature_path": config["view_feature_path"],
        "view_feature_mmap": config.get("view_feature_mmap", True),
    }

    train_ds = ConditionVolumeDataset(
        file_names=train_files,
        verify_angles_once=config.get("verify_angles_once", False),
        **common_kwargs,
    )
    test_ds = ConditionVolumeDataset(
        file_names=test_files,
        verify_angles_once=False,
        **common_kwargs,
    )

    print(f"Condition train dataset: number of data: {len(train_ds)}")
    print(f"Condition validation dataset: number of data: {len(test_ds)}")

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
