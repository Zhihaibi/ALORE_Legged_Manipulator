"""Export the flat B2Z1 interaction policy for one CPU-controlled robot."""

import argparse
from pathlib import Path

import torch

from .b2z1_multiobj_wbc_gnn_plan.rsl_rl.actor_critic_physic import PhysicActorCritic


class DeploymentPolicy(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, history, graph_obs):
        return self.policy.act_inference(history, graph_obs)


@torch.no_grad()
def export_gnn(checkpoint: Path, output: Path):
    if checkpoint.resolve() == output.resolve():
        raise ValueError("Choose a different output path for the deployment model")
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "obs_norm_state_dict" in data or "privileged_obs_norm_state_dict" in data:
        raise ValueError("Only policies trained with empirical_normalization=False are supported")
    policy = PhysicActorCritic(
        770, 161, 9, actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128], activation="elu",
    )
    policy.load_state_dict(data["model_state_dict"], strict=True)
    module = DeploymentPolicy(policy).cpu().eval()
    # Fixed batch size and topology. Joint, command, pose and contact data are inputs.
    example = (torch.zeros(1, 770), torch.zeros(1, 161))
    traced = torch.jit.freeze(torch.jit.trace(module, example))
    # The robot should need only PyTorch to load the model.
    extra_ops = [op for op in torch.jit.export_opnames(traced)
                 if not op.startswith(("aten::", "prim::"))]
    if extra_ops:
        raise RuntimeError(f"Unsupported deployment operators: {extra_ops}")
    for inputs in (example, (torch.randn(1, 770), torch.randn(1, 161))):
        actual = traced(*inputs)
        if actual.shape != (1, 9) or not torch.isfinite(actual).all():
            raise ValueError("Invalid GNN policy output")
        torch.testing.assert_close(actual, module(*inputs), rtol=1e-4, atol=1e-5)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.save(traced, str(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export_gnn(args.checkpoint, args.output)
    print(f"Saved GNN policy to {args.output}")
