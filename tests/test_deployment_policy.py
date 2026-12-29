"""Exercise both CPU deployment contracts without ROS or robot hardware."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

from Deployment.B2_deploy.common.high_level_policy import (
    ArmKinematics, graph_observation, infer_actions, load_policy,
)
from Deployment.B2_deploy.config import Config


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "Deployment/B2_deploy/configs/b2z1.yaml"


class SingleInput(torch.nn.Module):
    def forward(self, history):
        return history[:, :9]


class DualInput(torch.nn.Module):
    def forward(self, history, graph):
        return history[:, :9] + graph[:, 138:147]


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "test.yaml"
        self.data = yaml.safe_load(CONFIG.read_text())
        self.high = self.data["high_level"]

    def config(self):
        self.path.write_text(yaml.safe_dump(self.data))
        return Config(self.path)

    def test_default_and_legacy_config(self):
        self.assertFalse(Config(CONFIG).use_gnn)
        for name in ("use_gnn", "gnn", "gnn_policy_path", "gnn_urdf_path", "arm_mount_xyz"):
            del self.high[name]
        self.high["high_level_policy_path"] = "single.pt"
        config = self.config()
        torch.jit.script(SingleInput()).save(config.high_level_policy_path)
        policy = load_policy(config)
        history = np.arange(770, dtype=np.float32)
        np.testing.assert_array_equal(infer_actions(policy, history), history[:9])
        with self.assertRaises(ValueError):
            infer_actions(policy, history * np.nan)

    def test_gnn_is_explicit_and_requires_two_inputs(self):
        self.high["use_gnn"] = "false"
        with self.assertRaises(ValueError):
            self.config()
        self.high.update(use_gnn=True, gnn_policy_path="graph.pt")
        del self.high["high_level_policy_path"]
        config = self.config()
        self.assertEqual(Path(config.high_level_policy_path), self.path.with_name("graph.pt"))
        np.testing.assert_allclose(config.default_angles_high_box[12:], [0, 2.71, -0.8, -0.5, 0, 0])
        self.assertEqual(config.action_clip_high[3], 0.05)
        torch.jit.script(SingleInput()).save(config.high_level_policy_path)
        with self.assertRaisesRegex(ValueError, "Incompatible GNN"):
            load_policy(config)
        torch.jit.script(DualInput()).save(config.high_level_policy_path)
        policy = load_policy(config)
        graph = np.zeros(161, dtype=np.float32)
        graph[138:140] = [1, 0.6]
        actions = infer_actions(policy, np.ones(770), graph)
        np.testing.assert_allclose(actions[:3], [2, 1.6, 1])

    def test_graph_matches_current_actor_frame_and_critic_layout(self):
        current = np.arange(70, dtype=np.float32)
        default = np.arange(19) + 100
        q = np.arange(19) + 200
        links = np.arange(49).reshape(7, 7)
        current[53:60] = links[-1]
        graph = graph_observation(current, default, q, links, True)
        expected = np.r_[current[:36], default[:18], q[:18], current[36:53],
                         links.ravel(), 1, current[60:67], np.zeros(15)]
        np.testing.assert_array_equal(graph, expected)
        self.assertEqual(graph.shape, (161,))
        self.assertEqual(graph.dtype, np.float32)
        self.assertEqual(graph_observation(current, default, q, links, False)[138], 0)

    def test_arm_kinematics(self):
        try:
            import pinocchio
        except ImportError:
            self.skipTest("Pinocchio is required for GNN deployment")
        urdf = CONFIG.parent / self.high["gnn_urdf_path"]
        mount = np.array(self.high["arm_mount_xyz"])
        fk = ArmKinematics(urdf, mount)
        links = fk(np.zeros(7))
        self.assertEqual(links.shape, (7, 7))
        np.testing.assert_allclose(links[0, :3], mount + [0, 0, 0.0585])
        np.testing.assert_allclose(links[-1, :3], mount + [0.0382, 0, 0.1605])
        np.testing.assert_allclose(links[:, 3:], np.tile([1, 0, 0, 0], (7, 1)))
        turned = fk([np.pi / 2, 0, 0, 0, 0, 0, 0])
        np.testing.assert_allclose(turned[-1, :3], mount + [0, 0.0382, 0.1605])
        np.testing.assert_allclose(turned[-1, 3:], [np.sqrt(0.5), 0, 0, np.sqrt(0.5)])


if __name__ == "__main__":
    unittest.main()
