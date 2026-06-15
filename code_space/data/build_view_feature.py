import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import yaml


class Geometry:
    def __init__(self, config):
        self.v_res = int(config["nVoxel"][0])
        self.v_spacing = float(np.asarray(config["dVoxel"])[0])
        self.dso = float(config["DSO"])
        self.dsd = float(config["DSD"])


def make_angles_from_projector(projector_cfg: dict) -> np.ndarray:
    n_views = (
        projector_cfg.get("n_porjections")
        or projector_cfg.get("n_projections")
        or projector_cfg.get("nProjections")
    )
    if n_views is None:
        raise KeyError("projector.n_porjections, n_projections, or nProjections is required")

    start_deg = float(projector_cfg.get("start_angle", 0.0))
    total_deg = float(projector_cfg.get("total_angle", 180.0))
    step = total_deg / float(n_views)
    angles_deg = start_deg + np.arange(int(n_views), dtype=np.float32) * step
    return (angles_deg * np.pi / 180.0).astype(np.float32)


def make_low_res_points(projector_cfg: dict) -> np.ndarray:
    n_voxel = np.asarray(projector_cfg["nVoxel"], dtype=np.int64)
    x, y, z = np.meshgrid(
        np.arange(n_voxel[0]),
        np.arange(n_voxel[1]),
        np.arange(n_voxel[2]),
        indexing="ij",
    )
    coords = np.stack([x.flatten(), y.flatten(), z.flatten()], axis=1).astype(np.float32)
    coords /= n_voxel.astype(np.float32) - 1.0
    return coords


def compute_spatial_features(
    points: np.ndarray,
    angles: np.ndarray,
    geometry: Geometry,
    eps: float = 1e-6,
) -> np.ndarray:
    pts = points.astype(np.float32).copy()
    pts[:, :2] -= 0.5
    pts[:, 2] = 0.5 - pts[:, 2]
    pts *= float(geometry.v_res) * float(geometry.v_spacing)

    d1 = float(geometry.dso)
    d2 = float(geometry.dsd)
    feats = []

    for angle in angles.astype(np.float32):
        source_world = np.array([d1 * np.cos(angle), d1 * np.sin(angle), 0.0], dtype=np.float32)
        inv_angle = -angle
        rot = np.array(
            [
                [np.cos(inv_angle), -np.sin(inv_angle), 0.0],
                [np.sin(inv_angle), np.cos(inv_angle), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )

        rotated_pts = pts @ rot.T
        rotated_src = rot @ source_world

        denom = np.maximum(rotated_src[0] - rotated_pts[:, 0], eps)
        t = d2 / denom
        log_t = np.log(t + eps)

        point_to_source = np.linalg.norm(rotated_pts - rotated_src, axis=1)
        det_y = rotated_pts[:, 1] * t
        det_z = rotated_pts[:, 2] * t
        det_x = rotated_src[0] - d2
        det_pts = np.stack([np.full_like(det_y, det_x), det_y, det_z], axis=1)
        point_to_detector = np.linalg.norm(det_pts - rotated_pts, axis=1)
        total = point_to_source + point_to_detector
        ratio = point_to_source / (total + eps)

        feats.append(np.stack([log_t, total, ratio], axis=-1))

    return np.stack(feats, axis=0).astype(np.float32)


def normalize_total(total: np.ndarray, mode: str, eps: float) -> Tuple[np.ndarray, Dict]:
    meta: Dict[str, float] = {"total_mode": mode}
    if mode == "per_view_minmax":
        t_min = total.min(axis=1, keepdims=True)
        t_max = total.max(axis=1, keepdims=True)
        return (total - t_min) / (t_max - t_min + eps), meta
    if mode == "none":
        return total, meta
    if mode == "case_quantile":
        q_low, q_high = np.percentile(total, [5, 95])
        meta.update({"q_low": float(q_low), "q_high": float(q_high)})
        return np.clip((total - q_low) / (q_high - q_low + eps), 0.0, 1.0), meta
    if mode == "log_quantile":
        total_log = np.log(total + eps)
        q_low, q_high = np.percentile(total_log, [5, 95])
        meta.update({"q_low": float(q_low), "q_high": float(q_high), "log_applied": True})
        return np.clip((total_log - q_low) / (q_high - q_low + eps), 0.0, 1.0), meta
    raise ValueError(f"Unsupported total_mode: {mode}")


def build_view_feature(
    spatial: np.ndarray,
    angles: np.ndarray,
    total_mode: str = "per_view_minmax",
    eps: float = 1e-6,
) -> Tuple[np.ndarray, Dict]:
    if spatial.ndim != 3 or spatial.shape[-1] != 3:
        raise ValueError(f"spatial must have shape [V,N,3], got {spatial.shape}")

    log_t = spatial[..., 0]
    total = spatial[..., 1]
    ratio = spatial[..., 2]
    total_norm, meta = normalize_total(total, total_mode, eps)
    ratio_m11 = 2.0 * np.clip(ratio, 1e-4, 1.0 - 1e-4) - 1.0

    cos_th = np.cos(angles).astype(np.float32)[:, None, None]
    sin_th = np.sin(angles).astype(np.float32)[:, None, None]
    cos_ex = np.broadcast_to(cos_th, (angles.shape[0], spatial.shape[1], 1))
    sin_ex = np.broadcast_to(sin_th, (angles.shape[0], spatial.shape[1], 1))

    view_feature = np.concatenate(
        [
            log_t[..., None].astype(np.float32),
            total_norm[..., None].astype(np.float32),
            ratio_m11[..., None].astype(np.float32),
            cos_ex,
            sin_ex,
        ],
        axis=-1,
    ).astype(np.float32)

    meta.update({"channels": ["log_t", "total_norm", "ratio_m11", "cos", "sin"]})
    return view_feature, meta


def compute_stats(spatial: np.ndarray) -> Dict:
    channel_names = ["log_t", "total", "ratio"]
    quantiles = [0.0, 0.01, 0.05, 0.5, 0.95, 0.99, 1.0]
    stats = {"global": {}, "per_view": {"total": []}}

    for i, name in enumerate(channel_names):
        values = spatial[..., i].reshape(-1)
        qs = np.quantile(values, quantiles)
        stats["global"][name] = {
            "min": float(qs[0]),
            "q01": float(qs[1]),
            "q05": float(qs[2]),
            "median": float(qs[3]),
            "q95": float(qs[4]),
            "q99": float(qs[5]),
            "max": float(qs[6]),
            "mean": float(values.mean()),
            "std": float(values.std()),
        }

    for view_idx in range(spatial.shape[0]):
        values = spatial[view_idx, :, 1]
        qs = np.quantile(values, quantiles)
        stats["per_view"]["total"].append(
            {
                "view": int(view_idx),
                "min": float(qs[0]),
                "q01": float(qs[1]),
                "q05": float(qs[2]),
                "median": float(qs[3]),
                "q95": float(qs[4]),
                "q99": float(qs[5]),
                "max": float(qs[6]),
                "mean": float(values.mean()),
                "std": float(values.std()),
            }
        )
    return stats


def build_from_geo_config(geo_config_path: str, total_mode: str = "per_view_minmax"):
    with Path(geo_config_path).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    projector = cfg["projector"]
    geometry = Geometry(projector)
    points = make_low_res_points(projector)
    angles = make_angles_from_projector(projector)
    spatial = compute_spatial_features(points, angles, geometry)
    view_feature, meta = build_view_feature(spatial, angles, total_mode=total_mode)
    return view_feature, spatial, angles, meta


def main():
    parser = argparse.ArgumentParser(
        description="Build precomputed view_feature [V,N,5] from a projector YAML config."
    )
    parser.add_argument("--geo-config", required=True, help="YAML file containing the projector config")
    parser.add_argument("--out-npy", required=True, help="Output .npy path for view_feature")
    parser.add_argument("--out-spatial-npy", default=None, help="Optional output .npy path for raw [V,N,3] features")
    parser.add_argument("--out-json", default=None, help="Optional output JSON path for metadata and stats")
    parser.add_argument(
        "--total-mode",
        default="per_view_minmax",
        choices=["per_view_minmax", "none", "case_quantile", "log_quantile"],
    )
    args = parser.parse_args()

    view_feature, spatial, angles, meta = build_from_geo_config(args.geo_config, total_mode=args.total_mode)

    out_npy = Path(args.out_npy)
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_npy, view_feature.astype(np.float32))
    print(f"[OK] view_feature saved: {out_npy} shape={view_feature.shape}")

    if args.out_spatial_npy:
        out_spatial = Path(args.out_spatial_npy)
        out_spatial.parent.mkdir(parents=True, exist_ok=True)
        np.save(out_spatial, spatial.astype(np.float32))
        print(f"[OK] spatial features saved: {out_spatial} shape={spatial.shape}")

    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        meta_out = {
            **meta,
            "angles_deg": (angles * 180.0 / np.pi).tolist(),
            "n_views": int(view_feature.shape[0]),
            "n_points": int(view_feature.shape[1]),
            "geo_config": str(Path(args.geo_config).resolve()),
            "raw_stats": compute_stats(spatial),
        }
        out_json.write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
        print(f"[OK] metadata saved: {out_json}")


if __name__ == "__main__":
    main()
