from copy import deepcopy

import numpy as np


class Geometry:
    def __init__(self, config):
        self.v_res = config["nVoxel"][0]
        self.p_res = config["nDetector"][0]
        self.v_spacing = np.array(config["dVoxel"])[0]
        self.p_spacing = np.array(config["dDetector"])[0]
        self.DSO = config["DSO"]
        self.DSD = config["DSD"]

    def coeff(self, points, angle):
        points = self._points_to_physical_space(points, angle)
        return self.DSD / (self.DSO - points[:, 0])

    def project(self, points, angle):
        points = self._points_to_physical_space(points, angle)
        coeff = self.DSD / (self.DSO - points[:, 0])
        d_points = points[:, [2, 1]] * coeff[:, None]
        d_points /= self.p_res * self.p_spacing
        d_points *= 2.0
        return d_points

    def calculate_spatial_attribute(self, points, angles):
        points = deepcopy(points).astype(float)
        points[:, :2] -= 0.5
        points[:, 2] = 0.5 - points[:, 2]
        points *= self.v_res * self.v_spacing

        views_spatial_attribute = []
        for angle in angles:
            angle_inv = -1.0 * angle
            rot_m = np.array(
                [
                    [np.cos(angle_inv), -np.sin(angle_inv), 0],
                    [np.sin(angle_inv), np.cos(angle_inv), 0],
                    [0, 0, 1],
                ]
            )
            rotated_points = points @ rot_m.T
            coeff = self.DSD / (self.DSO - rotated_points[:, 0])
            coeff_log = np.log(coeff)
            coeff_log_norm = (coeff_log - coeff_log.min()) / (
                coeff_log.max() - coeff_log.min() + 1e-8
            )

            detect_y = rotated_points[:, 1] * coeff
            detect_z = rotated_points[:, 2] * coeff
            detector_points = np.stack(
                [
                    np.full_like(detect_y, -(self.DSD - self.DSO)),
                    detect_y,
                    detect_z,
                ],
                axis=-1,
            )
            source_point = np.array([self.DSO, 0, 0])
            point_to_detector = np.linalg.norm(detector_points - rotated_points, axis=1)
            source_to_points = np.linalg.norm(rotated_points - source_point, axis=1)
            total_path_length = source_to_points + point_to_detector
            total_path_length_norm = (total_path_length - total_path_length.min()) / (
                total_path_length.max() - total_path_length.min() + 1e-8
            )
            distance_ratio = 1.0 - source_to_points / total_path_length

            views_spatial_attribute.append(
                np.stack(
                    [coeff_log_norm, distance_ratio, total_path_length_norm],
                    axis=-1,
                )
            )

        return np.stack(views_spatial_attribute, axis=0)

    def calculate_projection_distance_v2(self, points, angle):
        rotated_points = self._points_to_physical_space(points, angle)
        coeff = self.DSD / (self.DSO - rotated_points[:, 0])
        source_points = np.array([self.DSO, 0, 0])
        distances = np.linalg.norm(rotated_points - source_points, axis=1)
        cos_angle_from_source = rotated_points[:, 0] / distances
        cos_angle_from_source = np.clip(cos_angle_from_source, -1, 1)
        angle_from_source_rad = np.arccos(cos_angle_from_source)
        distances = (distances - distances.min()) / (distances.max() - distances.min())
        return distances, coeff, angle_from_source_rad

    def calculate_projection_distance(self, points, angle):
        rotated_points = self._points_to_physical_space(points, angle)
        source_to_point = self.DSO - rotated_points[:, 0]
        distances = np.abs(self.DSD - source_to_point)
        return distances / self.DSD

    def _points_to_physical_space(self, points, angle):
        points = deepcopy(points).astype(float)
        points[:, :2] -= 0.5
        points[:, 2] = 0.5 - points[:, 2]
        points *= self.v_res * self.v_spacing

        angle = -1.0 * angle
        rot_m = np.array(
            [
                [np.cos(angle), -np.sin(angle), 0],
                [np.sin(angle), np.cos(angle), 0],
                [0, 0, 1],
            ]
        )
        return points @ rot_m.T
