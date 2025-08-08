# utils/make_env.py

import gym
import numpy as np
import os
from typing import Callable, List, Optional
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.vec_env.base_vec_env import VecEnv


def make_env(
    env_class,
    data_path: str,
    rank: int,
    seed: int = 0,
    **env_kwargs
) -> Callable:
    """
    병렬 환경을 위한 환경 생성 함수
    """
    def _init() -> gym.Env:
        env_seed = seed + rank
        env = env_class(data_path=data_path, **env_kwargs)
        env.seed(env_seed)
        return env
    
    return _init


def make_vec_env(
    env_class,
    data_paths: List[str],
    n_envs: int = 8,
    seed: int = 0,
    start_method: str = 'spawn',
    **env_kwargs
) -> VecEnv:
    """
    벡터화된 병렬 환경 생성
    """
    assigned_paths = (
        data_paths * n_envs if len(data_paths) == 1
        else [data_paths[i % len(data_paths)] for i in range(n_envs)]
    )
    
    env_fns = [
        make_env(
            env_class=env_class,
            data_path=assigned_paths[i],
            rank=i,
            seed=seed,
            **env_kwargs
        )
        for i in range(n_envs)
    ]
    
    if n_envs == 1:
        return DummyVecEnv(env_fns)
    else:
        return SubprocVecEnv(env_fns, start_method=start_method)


class CustomVecNormalize:
    """
    벡터 환경용 정규화 래퍼
    관찰값과 보상을 정규화하여 학습 안정성 향상
    """
    def __init__(self, venv: VecEnv, norm_obs: bool = True, norm_reward: bool = True, 
                 clip_obs: float = 10.0, clip_reward: float = 10.0, gamma: float = 0.99):
        self.venv = venv
        self.norm_obs = norm_obs
        self.norm_reward = norm_reward
        self.clip_obs = clip_obs
        self.clip_reward = clip_reward
        self.gamma = gamma
        
        self.obs_mean = np.zeros(venv.observation_space.shape)
        self.obs_var = np.ones(venv.observation_space.shape)
        self.ret_mean = 0.0
        self.ret_var = 1.0
        self.ret = np.zeros(venv.num_envs)
        self.count = 1e-4
        
    def normalize_obs(self, obs: np.ndarray) -> np.ndarray:
        if self.norm_obs:
            obs = (obs - self.obs_mean) / np.sqrt(self.obs_var + 1e-8)
            obs = np.clip(obs, -self.clip_obs, self.clip_obs)
        return obs
    
    def normalize_reward(self, reward: np.ndarray) -> np.ndarray:
        if self.norm_reward:
            self.ret = self.ret * self.gamma + reward
            reward = reward / np.sqrt(self.ret_var + 1e-8)
            reward = np.clip(reward, -self.clip_reward, self.clip_reward)
        return reward
    
    def update_stats(self, obs: np.ndarray, reward: np.ndarray):
        if self.norm_obs:
            batch_mean = np.mean(obs, axis=0)
            batch_var = np.var(obs, axis=0)
            batch_count = obs.shape[0]
            
            delta = batch_mean - self.obs_mean
            total_count = self.count + batch_count
            
            self.obs_mean += delta * batch_count / total_count
            self.obs_var = (self.obs_var * self.count + batch_var * batch_count +
                            delta**2 * self.count * batch_count / total_count) / total_count
            self.count = total_count
        
        if self.norm_reward:
            batch_var = np.var(self.ret)
            self.ret_var = 0.99 * self.ret_var + 0.01 * batch_var
    
    def reset(self):
        obs = self.venv.reset()
        if self.norm_reward:
            self.ret.fill(0.0)
        return self.normalize_obs(obs)
    
    def step(self, actions):
        obs, reward, done, info = self.venv.step(actions)
        
        self.update_stats(obs, reward)
        
        obs = self.normalize_obs(obs)
        reward = self.normalize_reward(reward)
        
        if self.norm_reward:
            if isinstance(done, np.ndarray):
                self.ret[done] = 0.0
            else:
                done = np.array(done, dtype=bool)
                self.ret[done] = 0.0
        
        return obs, reward, done, info

    def save_stats(self, path: str):
        np.savez(path,
                 obs_mean=self.obs_mean,
                 obs_var=self.obs_var,
                 ret_var=self.ret_var)

    def load_stats(self, path: str):
        data = np.load(path)
        self.obs_mean = data["obs_mean"]
        self.obs_var = data["obs_var"]
        self.ret_var = data["ret_var"]

    def __getattr__(self, name):
        return getattr(self.venv, name)


def create_training_env(
    env_class,
    data_paths: List[str],
    n_envs: int = 8,
    normalize: bool = True,
    seed: int = 42,
    **env_kwargs
) -> VecEnv:
    """
    학습용 벡터 환경 생성 (정규화 포함)
    """
    vec_env = make_vec_env(
        env_class=env_class,
        data_paths=data_paths,
        n_envs=n_envs,
        seed=seed,
        **env_kwargs
    )
    
    if normalize:
        vec_env = CustomVecNormalize(vec_env)
    
    return vec_env
