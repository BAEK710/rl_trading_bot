# === [agents/ppo_agent.py] ===

import torch
import torch.nn as nn
from torch.distributions import Normal

class ActorCritic(nn.Module):
    def __init__(self, input_dim, hidden_dim, action_dim):
        super(ActorCritic, self).__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        self.actor_mean = nn.Linear(hidden_dim, action_dim)
        self.actor_log_std = nn.Parameter(torch.zeros(action_dim))
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        shared_out = self.shared(x)
        mean = self.actor_mean(shared_out)
        std = self.actor_log_std.exp().expand_as(mean)
        value = self.critic(shared_out)
        return mean, std, value

    def get_action(self, x):
        mean, std, _ = self.forward(x)
        dist = Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob

    def evaluate(self, x, action):
        mean, std, value = self.forward(x)
        dist = Normal(mean, std)
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy, value.squeeze(-1)


class PPOAgent:
    def __init__(self, input_dim, hidden_dim, action_dim, lr=3e-4, gamma=0.99, lam=0.95, eps_clip=0.2, vf_coef=0.5, ent_coef=0.01):
        self.gamma = gamma
        self.lam = lam
        self.eps_clip = eps_clip
        self.vf_coef = vf_coef
        self.ent_coef = ent_coef

        self.model = ActorCritic(input_dim, hidden_dim, action_dim)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

    def select_action(self, obs):
        with torch.no_grad():
            action, log_prob = self.model.get_action(obs)
        return action, log_prob

    def compute_gae(self, rewards, values, dones, next_value):
        gae = 0
        returns = []
        values = values + [next_value]
        for step in reversed(range(len(rewards))):
            delta = rewards[step] + self.gamma * values[step + 1] * (1 - dones[step]) - values[step]
            gae = delta + self.gamma * self.lam * (1 - dones[step]) * gae
            returns.insert(0, gae + values[step])
        return returns

    def update(self, obs, actions, log_probs_old, returns, advantages):
        for _ in range(10):
            mean, std, values = self.model.forward(obs)
            dist = Normal(mean, std)
            log_probs = dist.log_prob(actions).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1)

            ratio = (log_probs - log_probs_old).exp()
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            actor_loss = -torch.min(surr1, surr2).mean()
            critic_loss = (returns - values).pow(2).mean()
            loss = actor_loss + self.vf_coef * critic_loss - self.ent_coef * entropy.mean()

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
