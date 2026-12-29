import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, global_mean_pool

class EdgeConvWithEdgeAttr(MessagePassing):
    def __init__(self, mlp):
        super().__init__(aggr='max')  # EdgeConv 
        self.mlp = mlp

    def forward(self, x, edge_index, edge_attr):
        # x: [N, node_dim], edge_attr: [E, edge_dim]
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_i, x_j, edge_attr):
        # Concatenate x_i (central), x_j (neighbor), and edge_attr
        msg_input = torch.cat([x_i, x_j, edge_attr], dim=-1)
        return self.mlp(msg_input)

class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dims, out_dim):
        super().__init__()
        layers = []
        dims = [in_dim] + hidden_dims
        for i in range(len(dims)-1):
            layers.append(nn.Linear(dims[i], dims[i+1]))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(dims[-1], out_dim))
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.net(x)

def quat_inverse(q):
    """Conjugate unit quaternions in Isaac Lab's (w, x, y, z) order."""
    return torch.cat((q[:, :1], -q[:, 1:]), dim=-1)

def quat_mul(q1, q2):
    w1, v1 = q1[:, :1], q1[:, 1:]
    w2, v2 = q2[:, :1], q2[:, 1:]
    return torch.cat((
        w1 * w2 - (v1 * v2).sum(dim=-1, keepdim=True),
        w1 * v2 + w2 * v1 + torch.cross(v1, v2, dim=-1),
    ), dim=-1)

class InteractiveGNN(nn.Module):
    def __init__(self, node_dim=15, edge_dim=7, hidden_dim=64, out_dim=128):
        super().__init__()
        self.edge_mlp1 = MLP(node_dim * 2 + edge_dim, [64], hidden_dim)
        self.edge_mlp2 = MLP(hidden_dim * 2 + edge_dim, [64], hidden_dim)

        self.conv1 = EdgeConvWithEdgeAttr(self.edge_mlp1)
        self.conv2 = EdgeConvWithEdgeAttr(self.edge_mlp2)

        self.readout = MLP(hidden_dim, [64], out_dim)

    def forward(self, x, edge_index, edge_attr, batch):
        x = self.conv1(x, edge_index, edge_attr)
        x = F.relu(x)
        x = self.conv2(x, edge_index, edge_attr)
        x = F.relu(x)

        x_pool = global_mean_pool(x, batch)
        z = self.readout(x_pool)
        return z

    def build_interaction_graph(self, obs_seq, critic_obs):
        """
            obs_seq: Tensor of shape [num_env, history_len, num_actor_obs]

            node_features: [N_total, node_dim]
            edge_index: [2, E]
            edge_attr: [E, edge_dim]
            batch: [N_total]
        """
        num_env = obs_seq.shape[0]
        if critic_obs.shape != (num_env, 161):
            raise ValueError(f"Expected a [batch, 161] critic observation, got {critic_obs.shape}")
        device = critic_obs.device

        # Same order as _get_observations. Physical measurements after column
        # 145 are supervision for the critic/estimator, never graph inputs.
        q_delta, velocity, default_q, q, base_feat, _, command, links, contact, obj_pose = (
            critic_obs[:, :146].split((18, 18, 18, 18, 5, 9, 3, 49, 1, 7), dim=1)
        )
        # links = 89:138 (six arm links then EE). All joint fields use
        # the real robot layout: 12 leg joints followed by six arm joints.
        poses = links.reshape(num_env, 7, 7)
        arm = torch.stack((q[:, 12:], default_q[:, 12:], q_delta[:, 12:], velocity[:, 12:]), dim=-1)
        joint_feats = torch.cat((poses[:, :6], arm), dim=-1)
        ee_feat = torch.cat((poses[:, 6], contact), dim=-1)  # 131:139
        object_feat = torch.cat((obj_pose, command), dim=-1)  # 139:146 and 86:89
        base_feat_padded = F.pad(base_feat, (0, 6))
        ee_feat_padded = F.pad(ee_feat, (0, 3))
        object_feat_padded = F.pad(object_feat, (0, 1))

        # base + joints + ee + object → [B, 9, 11]
        all_nodes = torch.cat([
            base_feat_padded.unsqueeze(1),  # [B, 1, 11]
            joint_feats,                    # [B, 6, 11]
            ee_feat_padded.unsqueeze(1),    # [B, 1, 11]
            object_feat_padded.unsqueeze(1) # [B, 1, 11]
        ], dim=1)  # shape: [B, 9, 11]

        #  [1,0,0,0], [0,1,0,0], ...
        type_tensor = torch.tensor([
            [1,0,0,0],      # base
            [0,1,0,0],      # joint1
            [0,1,0,0],      # joint2
            [0,1,0,0],      # ...
            [0,1,0,0],
            [0,1,0,0],
            [0,1,0,0],
            [0,0,1,0],      # ee
            [0,0,0,1],      # object
        ], dtype=critic_obs.dtype, device=device).unsqueeze(0).expand(num_env, -1, -1)  # [B, 9, 4]

        #  node_feat: [B, 9, 15]
        node_features = torch.cat([all_nodes, type_tensor], dim=-1)  # [B, 9, 15]
        node_features = node_features.reshape(-1, 15)  # [B * 9, 15]

        # The base is the identity in its own frame, quaternion w first.
        base_pose = critic_obs.new_tensor([0., 0., 0., 1., 0., 0., 0.]).view(1, 1, 7)
        pose_table = torch.cat((base_pose.expand(num_env, -1, -1), poses, obj_pose[:, None]), dim=1)
        pose_table = pose_table.reshape(-1, 7)

        # --- batch vector ---
        batch = torch.arange(num_env, device=device).repeat_interleave(9)  # [B*9]

        # ======
        num_nodes_per_graph = 9
        local_edges = [(0, j) for j in range(1, 7)]  # base→joints
        local_edges += [(j, j+1) for j in range(1, 6)]  # joint chain
        local_edges.append((6, 7))  # last joint→ee
        local_edges.append((7, 8))  # ee→object
        local_edges += [(dst, src) for (src, dst) in local_edges]  # reverse edges

        num_edges_per_graph = len(local_edges)
        local_edges_tensor = torch.tensor(local_edges, dtype=torch.long, device=device)  # [E, 2]
        src_local, dst_local = local_edges_tensor[:, 0], local_edges_tensor[:, 1]  # [E]

        batch_offsets = torch.arange(num_env, device=device) * num_nodes_per_graph  # [B]
        batch_offsets = batch_offsets.view(-1, 1).expand(-1, num_edges_per_graph)   # [B, E]

        src_all = src_local.view(1, -1) + batch_offsets  # [B, E]
        dst_all = dst_local.view(1, -1) + batch_offsets  # [B, E]

        #  [2, B * E]
        edge_index = torch.stack([
            src_all.reshape(-1),  # [B * E]
            dst_all.reshape(-1)   # [B * E]
        ], dim=0)  # [2, B * E]

        # ======
        src, dst = edge_index
        pos_src = pose_table[src][:, :3]
        pos_dst = pose_table[dst][:, :3]
        rel_pos = pos_dst - pos_src  # [E, 3]

        quat_src = pose_table[src][:, 3:]
        quat_dst = pose_table[dst][:, 3:]
        q_src_inv = quat_inverse(quat_src)
        rel_quat = quat_mul(quat_dst, q_src_inv)  # [E, 4]

        edge_attr = torch.cat([rel_pos, rel_quat], dim=-1)  # [E, 7]

        return node_features, edge_index, edge_attr, batch
