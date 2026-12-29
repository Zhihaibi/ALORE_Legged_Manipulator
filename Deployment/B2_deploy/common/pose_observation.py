"""ROS poses use xyzw. The training observation stores xyz followed by wxyz."""

import numpy as np
from scipy.spatial.transform import Rotation


def hand_in_base(data):
    """Z1 forward kinematics in its arm frame, translated to the B2 base."""
    pose = np.asarray(data, dtype=float)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        return None
    norm = np.linalg.norm(pose[3:])
    if norm < 1e-6:
        return None
    return np.r_[pose[:3] + [0.2, 0.0, 0.15], pose[[6, 3, 4, 5]] / norm]


def object_in_base(data, hand_xyz, offset, target=None):
    """Read the selected world-space measurement from /env_obs.

    Each row is xyz, yaw, xyzw. Optional trailing flags distinguish fresh
    detections from cached planning locations. Older FSMs omit the target ID.
    """
    packet = np.asarray(data, dtype=float)
    if packet.shape not in ((40,), (44,)):
        return None
    rows = packet[:40].reshape(5, 8)
    valid = np.isfinite(rows).all(axis=1) & (np.linalg.norm(rows[:, 4:], axis=1) > 1e-6)
    if not valid[0]:
        return None
    valid = valid[1:]
    if packet.size == 44:
        valid &= packet[40:] == 1
    base, objects = rows[0], rows[1:]
    base_from_world = Rotation.from_quat(base[4:]).inv()
    if target is None:
        # Compare positions in the same frame even when the robot turns.
        candidates = np.flatnonzero(valid)
        if not candidates.size:
            return None
        relative = base_from_world.apply(objects[candidates, :3] - base[:3])
        target = candidates[np.argmin(np.linalg.norm(relative - hand_xyz, axis=1))]
    elif target not in range(4) or not valid[int(target)]:
        return None

    obj = objects[int(target)]
    position = base_from_world.apply(obj[:3] - base[:3]) - offset
    quat = (base_from_world * Rotation.from_quat(obj[4:])).as_quat()
    return np.r_[position, quat[[3, 0, 1, 2]]]
