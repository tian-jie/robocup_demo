"""Actor-only inference wrapper. Network layout must match rl_play/code/utils/model.py."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from rl_play_node.obs_contract import NUM_ACTIONS, NUM_OBS, NUM_STACK

_CFG = {
    "env": {
        "num_observations": NUM_OBS,
        "num_critic_obs": 70,
        "num_privileged_obs": 14,
        "num_actions": NUM_ACTIONS,
    },
    "algorithm": {"history_embedding_dim": 64},
    "runner": {"num_stack": NUM_STACK},
}


class PolicyRunner:
    def __init__(self, checkpoint: Optional[str], device: str = "cpu"):
        self.model = None
        self.device = device
        self.checkpoint = checkpoint
        if not checkpoint:
            return
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("PyTorch is required to load the rl_play checkpoint") from exc

        from rl_play_node.actor_critic import ActorCritic

        path = Path(checkpoint)
        if not path.is_file():
            raise FileNotFoundError(f"rl_play checkpoint not found: {checkpoint}")

        self.torch = torch
        self.model = ActorCritic(_CFG).to(device)
        try:
            payload = torch.load(str(path), map_location=device, weights_only=True)
        except TypeError:
            payload = torch.load(str(path), map_location=device)
        state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
        self.model.load_state_dict(state, strict=False)
        self.model.eval()

    def infer(self, obs: np.ndarray, stacked_obs: np.ndarray) -> np.ndarray:
        if self.model is None:
            return np.zeros(NUM_ACTIONS, dtype=np.float32)
        torch = self.torch
        with torch.no_grad():
            obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            stack_t = torch.tensor(stacked_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            action = self.model(obs_t, stack_t).squeeze(0).cpu().numpy()
        return np.asarray(action, dtype=np.float32)
