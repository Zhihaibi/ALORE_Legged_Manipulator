"""CPU inference and the sensor-backed part of the B2Z1 graph observation."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation


class ArmKinematics:
    """Compute the six link frames and gripper stator in training order."""

    def __init__(self, urdf, mount_xyz):
        import pinocchio as pin  # Only the GNN path needs the model on the B2.

        self.pin = pin
        self.model = pin.buildModelFromUrdf(str(urdf))
        self.data = self.model.createData()
        expected = [f"joint{i}" for i in range(1, 7)] + ["jointGripper"]
        if self.model.nq != 7 or list(self.model.names)[1:] != expected:
            raise ValueError("Expected the Z1 URDF with six arm joints followed by jointGripper")
        names = [f"link{i:02d}" for i in range(1, 7)] + ["gripperStator"]
        self.frames = [self.model.getFrameId(name, pin.FrameType.BODY) for name in names]
        if any(i >= self.model.nframes for i in self.frames):
            raise ValueError("Missing a required Z1 frame in the URDF")
        self.mount_xyz = np.asarray(mount_xyz)

    def __call__(self, arm_q):
        self.pin.framesForwardKinematics(self.model, self.data, np.asarray(arm_q, dtype=float))
        frames = [self.data.oMf[i] for i in self.frames]
        xyz = np.stack([frame.translation for frame in frames]) + self.mount_xyz
        xyzw = Rotation.from_matrix(np.stack([frame.rotation for frame in frames])).as_quat()
        return np.column_stack((xyz, xyzw[:, [3, 0, 1, 2]]))


def graph_observation(current, default_q, q, links, contact):
    """Mirror _get_observations. Only columns 0 through 145 reach InteractiveGNN."""
    graph = np.zeros(161, dtype=np.float32)
    graph[:36] = current[:36]             # joint deltas and scaled velocities
    graph[36:54] = default_q[:18]
    graph[54:72] = q[:18]
    graph[72:89] = current[36:53]         # IMU, last action, scaled velocity command
    graph[89:131] = links[:6].reshape(-1)
    graph[131:138] = current[53:60]       # same gripper pose as the actor
    graph[138] = contact
    graph[139:146] = current[60:67]       # selected object in base frame
    # The remaining 15 training-only supervision values are never read by the actor.
    return graph


@torch.no_grad()
def infer_actions(policy, history, graph=None):
    inputs = (torch.as_tensor(history, dtype=torch.float32).unsqueeze(0),)
    if graph is not None:
        inputs += (torch.as_tensor(graph, dtype=torch.float32).unsqueeze(0),)
    if not all(torch.isfinite(x).all() for x in inputs):
        raise ValueError("Non-finite policy observation")
    action = policy(*inputs)
    if action.shape not in ((1, 9), (9,)) or not torch.isfinite(action).all():
        raise ValueError("High-level policy must return nine finite actions")
    return action.reshape(9).numpy()


def load_policy(config):
    """Verify the configured signature before opening any motor command channels."""
    policy = torch.jit.load(config.high_level_policy_path, map_location="cpu").eval()
    history = np.zeros(config.num_obs_high, dtype=np.float32)
    graph = np.zeros(161, dtype=np.float32) if config.use_gnn else None
    try:
        infer_actions(policy, history, graph)
    except (RuntimeError, ValueError, TypeError) as exc:
        mode = "GNN (770, 161)" if config.use_gnn else "single-input (770)"
        raise ValueError(f"Incompatible {mode} policy at {config.high_level_policy_path}") from exc
    return policy
