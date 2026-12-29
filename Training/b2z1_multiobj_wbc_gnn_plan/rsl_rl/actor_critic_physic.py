# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
from torch.distributions import Normal

from rsl_rl.modules import ActorCritic
from .physic_estimator import PhysicEstimator
from rsl_rl.utils import resolve_nn_activation
from .interactive_gnn import InteractiveGNN 


class PhysicActorCritic(ActorCritic):

    def __init__(
        self,
        num_actor_obs,
        num_critic_obs,
        num_actions,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="elu",
        init_noise_std=1.0,
        noise_std_type: str = "scalar",
        **kwargs,
    ):
        self.history_length = 11
        graph_dim = 128
        velocity_dim = 3
        actor_dim = num_actor_obs + self.history_length * velocity_dim + graph_dim

        super().__init__(
            num_actor_obs=actor_dim,
            num_critic_obs=num_critic_obs,
            num_actions=num_actions,
            actor_hidden_dims=actor_hidden_dims,
            critic_hidden_dims=critic_hidden_dims,
            activation=activation,
            init_noise_std=init_noise_std,
            noise_std_type=noise_std_type,
            **kwargs
        )

        if not hasattr(self, 'device'):
            self.device = kwargs.get('device', 'cpu')

        self.num_actor_obs = int(num_actor_obs / self.history_length)

        activation = resolve_nn_activation(activation)

        # multi-head actor policy
        shared_layers = []
        shared_layers.append(nn.Linear(actor_dim, actor_hidden_dims[0]))
        shared_layers.append(activation)
        for i in range(len(actor_hidden_dims) - 1):
            shared_layers.append(nn.Linear(actor_hidden_dims[i], actor_hidden_dims[i+1]))
            shared_layers.append(activation)
        self.shared_mlp = nn.Sequential(*shared_layers)

        # base control 
        self.base_head = nn.Linear(actor_hidden_dims[-1], 3)
        # arm control 
        self.arm_head = nn.Linear(actor_hidden_dims[-1], 6)

        # Add a physic estimator
        self.physic_estimator = PhysicEstimator(
            input_dim = self.num_actor_obs,  # Assuming actor obs is used for estimation
            output_dim=velocity_dim,  # vx, vy, yaw rate
            device=self.device
        )
        print(f'Estimator: {self.physic_estimator}')

        ## add the interactive GNN
        self.interactive_gnn = InteractiveGNN(
            node_dim=15, # node feature dimension
            edge_dim=7,  # edge feature dimension
            hidden_dim=64,
            out_dim=graph_dim
        )

        self.num_one_step_obs = num_actor_obs  # Number of observations used for one-step prediction

    def _action_mean(self, observations, critic_observations, velocity):
        batch_size = observations.shape[0]
        history = observations.view(batch_size, self.history_length, self.num_actor_obs)
        estimated_velocity = velocity.unsqueeze(1).expand(-1, self.history_length, -1)
        augmented = torch.cat((history, estimated_velocity), dim=-1)
        graph = self.interactive_gnn.build_interaction_graph(history, critic_observations)
        embedding = self.interactive_gnn(*graph)
        features = self.shared_mlp(torch.cat((augmented.flatten(1), embedding), dim=-1))
        return torch.cat((self.base_head(features), self.arm_head(features)), dim=-1)

    def update_distribution(self, observations, critic_observations):
        # The estimator is trained separately from the policy.
        with torch.no_grad():
            velocity = self.physic_estimator(observations)
        mean = self._action_mean(observations, critic_observations, velocity)

        # compute standard deviation
        if self.noise_std_type == "scalar":
            std = self.std.expand_as(mean)
        elif self.noise_std_type == "log":
            std = torch.exp(self.log_std).expand_as(mean)
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")
        # create distribution
        self.distribution = Normal(mean, std)


    def act(self, observations, critic_observations, **kwargs):
        self.update_distribution(observations, critic_observations)
        return self.distribution.sample()


    def act_inference(self, observations, critic_observations):
        velocity = self.physic_estimator(observations)
        return self._action_mean(observations, critic_observations, velocity)
