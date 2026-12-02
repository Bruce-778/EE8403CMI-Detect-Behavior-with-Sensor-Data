"""IMU/ToF physical feature extraction, phase-wise Mixup, and sequence collation."""
import random

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R
import torch
from torch.utils.data import Dataset


def normalize_quaternion(quat):
    """Normalize quaternion to unit length."""
    norm = np.linalg.norm(quat, axis=-1, keepdims=True)
    norm = np.where(norm > 1e-8, norm, 1.0)
    return quat / norm


def quaternion_to_6d_rotation(quat):
    """Convert quaternion array in [x, y, z, w] format to 6D rotation representation."""
    if quat.ndim == 1:
        quat = quat.reshape(1, -1)

    has_nan = np.any(np.isnan(quat), axis=-1)
    result = np.full((*quat.shape[:-1], 6), np.nan)

    valid_mask = ~has_nan & ~np.all(np.isclose(quat, 0), axis=-1)
    if not np.any(valid_mask):
        return result

    valid_quat = quat[valid_mask]
    try:
        valid_quat_norm = normalize_quaternion(valid_quat)
        rotation_matrices = R.from_quat(valid_quat_norm).as_matrix()
        result[valid_mask] = rotation_matrices[:, :, :2].reshape(-1, 6)
    except (ValueError, RuntimeError):
        pass

    return result


def remove_gravity_from_acc(acc_data, rot_data, gravity_world=np.array([0, 0, 9.81])):
    """Remove gravity component from acceleration data."""
    acc_values = acc_data[['acc_x', 'acc_y', 'acc_z']].values if isinstance(acc_data, pd.DataFrame) else acc_data
    quat_values = rot_data[['rot_x', 'rot_y', 'rot_z', 'rot_w']].values if isinstance(rot_data, pd.DataFrame) else rot_data

    num_samples = acc_values.shape[0]
    linear_accel = np.full_like(acc_values, np.nan)

    for i in range(num_samples):
        if np.any(np.isnan(acc_values[i])) or np.any(np.isnan(quat_values[i])):
            linear_accel[i, :] = np.nan
            continue
        if np.all(np.isclose(quat_values[i], 0)):
            linear_accel[i, :] = acc_values[i, :]
            continue
        try:
            quat_norm = normalize_quaternion(quat_values[i:i + 1])[0]
            rotation = R.from_quat(quat_norm)
            gravity_sensor_frame = rotation.apply(gravity_world, inverse=True)
            linear_accel[i, :] = acc_values[i, :] - gravity_sensor_frame
        except (ValueError, RuntimeError):
            linear_accel[i, :] = np.nan

    return linear_accel


def calculate_angular_velocity_from_quat(rot_data, time_delta=1 / 200):
    """Calculate angular velocity from quaternion sequence."""
    quat_values = rot_data[['rot_x', 'rot_y', 'rot_z', 'rot_w']].values if isinstance(rot_data, pd.DataFrame) else rot_data

    num_samples = quat_values.shape[0]
    angular_vel = np.full((num_samples, 3), np.nan)

    for i in range(num_samples - 1):
        q_t = quat_values[i]
        q_t_plus_dt = quat_values[i + 1]
        if (np.any(np.isnan(q_t)) or np.any(np.isnan(q_t_plus_dt))
                or np.all(np.isclose(q_t, 0)) or np.all(np.isclose(q_t_plus_dt, 0))):
            angular_vel[i, :] = np.nan
            continue
        try:
            q_t_norm = normalize_quaternion(q_t.reshape(1, -1))[0]
            q_t_plus_dt_norm = normalize_quaternion(q_t_plus_dt.reshape(1, -1))[0]
            delta_rot = R.from_quat(q_t_norm).inv() * R.from_quat(q_t_plus_dt_norm)
            angular_vel[i, :] = delta_rot.as_rotvec() / time_delta
        except (ValueError, RuntimeError):
            angular_vel[i, :] = np.nan

    return angular_vel


def make_feature_from_np(data, tof):
    """Compute 15D physical IMU features and handedness-aligned ToF arrays."""
    acc = data[:, :3].copy()
    rot = data[:, 3:7].copy()
    handedness = data[0, 7]

    feat = acc.copy()
    rot_6d = quaternion_to_6d_rotation(rot)
    feat = np.concatenate([feat, rot_6d], axis=1)

    angular_velocity = calculate_angular_velocity_from_quat(rot)
    feat = np.concatenate([feat, angular_velocity], axis=1)

    linear_acc = remove_gravity_from_acc(acc, rot)
    feat = np.concatenate([feat, linear_acc], axis=1)

    feat = np.nan_to_num(feat, nan=0.0).astype(np.float32)

    if handedness == 0:
        feat[:, 0] *= -1.0
        feat[:, 3] *= -1.0
        feat[:, 7] *= -1.0
        feat[:, 10] *= -1.0
        feat[:, 11] *= -1.0
        feat[:, 12] *= -1.0

        tof3 = tof[:, -64 * 3:-64 * 2].reshape(tof.shape[0], 8, 8)[:, ::-1, :].reshape(tof.shape[0], -1)
        tof5 = tof[:, -64:].reshape(tof.shape[0], 8, 8)[:, ::-1, :].reshape(tof.shape[0], -1)
        tof[:, -64 * 3:-64 * 2] = tof5
        tof[:, -64:] = tof3

    return feat, tof


class MixupDataset(Dataset):
    """Dataset wrapper implementing phase-wise Mixup."""

    def __init__(self, dataset: Dataset, alpha: float = 0.2, num_classes: int = 72):
        self.dataset = dataset
        self.alpha = alpha
        self.num_classes = num_classes

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int):
        x1, _, y1, phases1 = self.dataset[idx]
        idx2 = random.randint(0, len(self.dataset) - 1)
        x2, _, y2, phases2 = self.dataset[idx2]

        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
            if lam < 0.5:
                lam = 1.0 - lam
        else:
            lam = 1.0

        mixed_x, mixed_length, mixed_phases = self._mixup_by_phase(
            x1, phases1, x2, phases2, lam
        )

        if y1.dim() > 0:
            mixed_y = lam * y1 + (1 - lam) * y2
        else:
            y1_onehot = torch.zeros(self.num_classes)
            y2_onehot = torch.zeros(self.num_classes)
            y1_onehot[y1] = 1.0
            y2_onehot[y2] = 1.0
            mixed_y = lam * y1_onehot + (1 - lam) * y2_onehot

        return mixed_x, mixed_length, mixed_y, mixed_phases

    def _mixup_by_phase(self, x1, phases1, x2, phases2, lam):
        phase_indices = {}
        for phase in [0, 1, 2]:
            idx1 = (phases1 == phase).nonzero(as_tuple=True)[0]
            idx2 = (phases2 == phase).nonzero(as_tuple=True)[0]
            phase_indices[phase] = (idx1, idx2)

        mixed_segments = []
        mixed_phase_segments = []

        for phase in [0, 1, 2]:
            idx1, idx2 = phase_indices[phase]
            if len(idx1) == 0 and len(idx2) == 0:
                continue
            elif len(idx1) == 0:
                seg2 = x2[idx2]
                mixed_segments.append(seg2)
                mixed_phase_segments.append(torch.full((len(idx2),), phase, dtype=torch.long))
            elif len(idx2) == 0:
                seg1 = x1[idx1]
                mixed_segments.append(seg1)
                mixed_phase_segments.append(torch.full((len(idx1),), phase, dtype=torch.long))
            else:
                seg1 = x1[idx1]
                seg2 = x2[idx2]
                if len(seg1) < len(seg2):
                    seg2 = seg2[:len(seg1)]
                elif len(seg1) > len(seg2):
                    padding = seg1[len(seg2):]
                    seg2 = torch.cat([seg2, padding], dim=0)

                mixed_seg = lam * seg1 + (1 - lam) * seg2
                mixed_seg = torch.where(seg1 == 0, torch.zeros_like(seg1), mixed_seg)
                mixed_seg = torch.where(seg2 == 0, seg1, mixed_seg)

                mixed_segments.append(mixed_seg)
                mixed_phase_segments.append(torch.full((len(seg1),), phase, dtype=torch.long))

        if mixed_segments:
            mixed_x = torch.cat(mixed_segments, dim=0)
            mixed_phases = torch.cat(mixed_phase_segments, dim=0)
            mixed_length = torch.tensor(len(mixed_x), dtype=torch.long)
        else:
            mixed_x = torch.zeros(1, x1.shape[1])
            mixed_phases = torch.tensor([-1], dtype=torch.long)
            mixed_length = torch.tensor(1, dtype=torch.long)

        return mixed_x, mixed_length, mixed_phases


def collate_fn(batch):
    """Right-pad variable-length feature and phase sequences for batching."""
    xs, lengths, ys, phases = zip(*batch)
    lengths = torch.stack(lengths)
    max_len = lengths.max().item()
    feat_dim = xs[0].shape[1]

    padded = torch.zeros(len(batch), max_len, feat_dim, dtype=torch.float32)
    padded_phases = torch.full((len(batch), max_len), -1, dtype=torch.long)

    for i, (seq, length, phase) in enumerate(zip(xs, lengths, phases)):
        padded[i, :length.item()] = seq
        padded_phases[i, :length.item()] = phase

    stacked_ys = torch.stack(ys)
    return padded, lengths, stacked_ys, padded_phases
