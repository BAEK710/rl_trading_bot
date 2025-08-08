import numpy as np
import torch
from typing import Optional, Generator, NamedTuple
from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler


class RolloutBufferSamples(NamedTuple):
    observations: torch.Tensor
    actions: torch.Tensor
    old_values: torch.Tensor
    old_log_prob: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor


class RolloutBuffer:
    def __init__(
        self,
        buffer_size: int,
        observation_space_shape: tuple,
        action_space_shape: tuple,
        device: torch.device = torch.device("cpu"),
        gae_lambda: float = 0.95,
        gamma: float = 0.99,
        n_envs: int = 1,
    ):
        self.buffer_size = buffer_size
        self.observation_space_shape = observation_space_shape
        self.action_space_shape = action_space_shape
        self.device = device
        self.gae_lambda = gae_lambda
        self.gamma = gamma
        self.n_envs = n_envs
        self.reset()

    def reset(self) -> None:
        self.observations = np.zeros((self.buffer_size, self.n_envs) + self.observation_space_shape, dtype=np.float32)
        self.actions = np.zeros((self.buffer_size, self.n_envs) + self.action_space_shape, dtype=np.float32)
        self.rewards = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.returns = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.episode_starts = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.values = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.log_probs = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.advantages = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.pos = 0
        self.full = False

    def add(self, obs, action, reward, episode_start, value, log_prob) -> None:
        self.observations[self.pos] = np.array(obs, dtype=np.float32).copy()
        self.actions[self.pos] = np.array(action, dtype=self.actions.dtype).copy()
        self.rewards[self.pos] = np.array(reward, dtype=np.float32).copy()
        self.episode_starts[self.pos] = np.array(episode_start, dtype=np.float32).copy()
        self.values[self.pos] = value.clone().cpu().numpy().flatten()
        self.log_probs[self.pos] = log_prob.clone().cpu().numpy().flatten()
        self.pos += 1
        if self.pos == self.buffer_size:
            self.full = True

    def compute_returns_and_advantage(self, last_values: torch.Tensor, dones: np.ndarray) -> None:
        last_gae_lam = 0
        for step in reversed(range(self.buffer_size)):
            if step == self.buffer_size - 1:
                nextnonterminal = 1.0 - np.asarray(dones, dtype=np.float32)
                nextvalues = last_values.cpu().numpy()
            else:
                nextnonterminal = 1.0 - self.episode_starts[step + 1]
                nextvalues = self.values[step + 1]

            delta = self.rewards[step] + self.gamma * nextvalues * nextnonterminal - self.values[step]
            last_gae_lam = delta + self.gamma * self.gae_lambda * nextnonterminal * last_gae_lam
            self.advantages[step] = last_gae_lam

        self.returns = self.advantages + self.values
        self.normalize_advantages()

    def normalize_advantages(self) -> None:
        flat_adv = self.swap_and_flatten(self.advantages).cpu().numpy()
        mean_adv = np.mean(flat_adv)
        std_adv = np.std(flat_adv)
        std_adv = max(std_adv, 1e-8)
        self.advantages = (self.advantages - mean_adv) / std_adv

    def get(self, batch_size: Optional[int] = None) -> Generator[RolloutBufferSamples, None, None]:
        assert self.full, "RolloutBuffer is not full yet."

        indices = np.random.permutation(self.buffer_size * self.n_envs)
        if batch_size is None:
            batch_size = self.buffer_size * self.n_envs

        obs = self.swap_and_flatten(self.observations)
        actions = self.swap_and_flatten(self.actions)
        values = self.swap_and_flatten(self.values)
        log_probs = self.swap_and_flatten(self.log_probs)
        advantages = self.swap_and_flatten(self.advantages)
        returns = self.swap_and_flatten(self.returns)

        for batch_indices in BatchSampler(SubsetRandomSampler(indices), batch_size, drop_last=True):
            yield RolloutBufferSamples(
                observations=obs[batch_indices],
                actions=actions[batch_indices],
                old_values=values[batch_indices],
                old_log_prob=log_probs[batch_indices],
                advantages=advantages[batch_indices],
                returns=returns[batch_indices],
            )

    def swap_and_flatten(self, arr: np.ndarray) -> torch.Tensor:
        shape = arr.shape
        if len(shape) < 3:
            shape = (*shape, 1)
        return torch.tensor(arr.swapaxes(0, 1).reshape(shape[0] * shape[1], *shape[2:]), 
                            device=self.device, dtype=torch.float32)
