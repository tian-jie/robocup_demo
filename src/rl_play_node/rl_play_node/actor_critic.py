"""Copy of the deploy-time ActorCritic from rl_play/code/utils/model.py (no IsaacGym)."""

import torch


class ActorCritic(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.critics = torch.nn.ModuleList(
            [
                torch.nn.Sequential(
                    torch.nn.Linear(self.cfg["env"]["num_critic_obs"], 256),
                    torch.nn.ELU(),
                    torch.nn.Linear(256, 256),
                    torch.nn.ELU(),
                    torch.nn.Linear(256, 128),
                    torch.nn.ELU(),
                    torch.nn.Linear(128, 1),
                ),
                torch.nn.Sequential(
                    torch.nn.Linear(self.cfg["env"]["num_critic_obs"], 256),
                    torch.nn.ELU(),
                    torch.nn.Linear(256, 256),
                    torch.nn.ELU(),
                    torch.nn.Linear(256, 128),
                    torch.nn.ELU(),
                    torch.nn.Linear(128, 1),
                ),
            ]
        )
        self.actor = torch.nn.Sequential(
            torch.nn.Linear(
                self.cfg["env"]["num_observations"] + self.cfg["algorithm"]["history_embedding_dim"],
                256,
            ),
            torch.nn.ELU(),
            torch.nn.Linear(256, 256),
            torch.nn.ELU(),
            torch.nn.Linear(256, 128),
            torch.nn.ELU(),
            torch.nn.Linear(128, self.cfg["env"]["num_actions"]),
        )
        self.encoder = torch.nn.Sequential(
            torch.nn.Linear(self.cfg["env"]["num_observations"] * self.cfg["runner"]["num_stack"], 1024),
            torch.nn.ELU(),
            torch.nn.Linear(1024, 128),
            torch.nn.ELU(),
            torch.nn.Linear(128, self.cfg["algorithm"]["history_embedding_dim"]),
        )
        self.decoder = torch.nn.Sequential(
            torch.nn.Linear(self.cfg["algorithm"]["history_embedding_dim"], 128),
            torch.nn.ELU(),
            torch.nn.Linear(128, 128),
            torch.nn.ELU(),
            torch.nn.Linear(128, self.cfg["env"]["num_privileged_obs"]),
        )
        self.logstd = torch.nn.Parameter(torch.full((self.cfg["env"]["num_actions"],), fill_value=-2.0))

    def forward(self, obs, stacked_obs):
        embedding = self.encoder(stacked_obs.flatten(start_dim=-2))
        return self.actor(torch.cat((obs, embedding), dim=-1))
