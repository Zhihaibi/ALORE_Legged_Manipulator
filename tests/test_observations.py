"""CPU regression tests for the training graph and deployment pose conventions."""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from Deployment.B2_deploy.common.pose_observation import hand_in_base, object_in_base

# Import just the graph module without launching Isaac Lab.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Training/b2z1_multiobj_wbc_gnn_plan/rsl_rl"))
from interactive_gnn import InteractiveGNN
sys.path.pop(0)


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.net = InteractiveGNN()
        self.history = torch.zeros(2, 11, 70)

    def test_critic_columns_and_batch_boundaries(self):
        obs = torch.arange(322, dtype=torch.float32).reshape(2, 161)
        nodes, edges, attrs, batch = self.net.build_interaction_graph(self.history, obs)
        x = nodes.view(2, 9, 15)
        torch.testing.assert_close(x[:, 0, :5], obs[:, 72:77])
        for i in range(6):
            torch.testing.assert_close(x[:, i+1, :7], obs[:, 89+7*i:96+7*i])
            torch.testing.assert_close(x[:, i+1, 7:11], obs[:, [66+i, 48+i, 12+i, 30+i]])
        torch.testing.assert_close(x[:, 7, :8], obs[:, 131:139])
        torch.testing.assert_close(x[:, 8, :7], obs[:, 139:146])
        torch.testing.assert_close(x[:, 8, 7:10], obs[:, 86:89])
        self.assertEqual(attrs.shape, (52, 7))
        torch.testing.assert_close(batch[edges[0]], batch[edges[1]])
        obs[:, 146:] = torch.nan
        graph = self.net.build_interaction_graph(self.history, obs)
        torch.testing.assert_close(graph, (nodes, edges, attrs, batch))
        with self.assertRaises(ValueError):
            self.net.build_interaction_graph(self.history, obs[:, :-1])

    def test_relative_quaternions_and_forward(self):
        obs = torch.zeros(2, 161)
        obs[:, 92:138:7] = 1  # identity on every link and EE
        obs[:, 139:146] = torch.tensor([1, 2, 3, 0.8, 0, 0, 0.6])
        graph = self.net.build_interaction_graph(self.history, obs)
        _, (src, dst), attrs, _ = graph
        torch.testing.assert_close(attrs[(src == 7) & (dst == 8)], obs[:1, 139:146])
        reverse = torch.tensor([[-1., -2., -3., 0.8, 0., 0., -0.6]])
        torch.testing.assert_close(attrs[(src == 8) & (dst == 7)], reverse)
        result = self.net(*graph)
        self.assertEqual(result.shape, (2, 128))
        self.assertTrue(torch.isfinite(result).all())


class PoseTests(unittest.TestCase):
    def setUp(self):
        # A 90 degree turn puts the gripper along world +y.
        self.rows = np.zeros((5, 8))
        self.rows[0] = [2, 3, 1, np.pi / 2, *Rotation.from_euler("z", 90, degrees=True).as_quat()]
        self.rows[1] = [3, 3, 1, 0, 0, 0, 0, 1]
        self.rows[2] = [2, 4, 1, np.pi, 0, 0, 1, 0]
        self.hand = hand_in_base([0.8, 0, -0.15, 0, 0, 0, 2])
        self.offset = [0, 0, 0.1]

    def test_nearest_in_base_and_explicit_target(self):
        np.testing.assert_allclose(self.hand, [1, 0, 0, 1, 0, 0, 0])
        packet = self.rows.ravel()
        s = np.sqrt(0.5)
        nearest = object_in_base(packet, self.hand[:3], self.offset)
        np.testing.assert_allclose(nearest, [1, 0, -0.1, s, 0, 0, s], atol=1e-7)
        selected = object_in_base(packet, self.hand[:3], self.offset, target=0)
        np.testing.assert_allclose(selected, [0, -1, -0.1, s, 0, 0, -s], atol=1e-7)
        self.rows[1, 1] += 0.4
        moved = object_in_base(packet, self.hand[:3], self.offset, target=0)
        self.assertAlmostEqual(moved[0] - selected[0], 0.4)

    def test_no_substitution_for_missing_or_stale_target(self):
        self.assertIsNone(hand_in_base(np.zeros(7)))
        packet = np.r_[self.rows.ravel(), 0, 1, 1, 1]
        for index in (0, 2, 3, 4, -1):
            self.assertIsNone(object_in_base(packet, self.hand[:3], self.offset, index))
        packet[16] = np.nan
        self.assertIsNone(object_in_base(packet, self.hand[:3], self.offset, 1))
        self.assertIsNone(object_in_base(packet[:32], self.hand[:3], self.offset))


if __name__ == "__main__":
    unittest.main()
