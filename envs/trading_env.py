# === [envs/trading_env.py] 병렬 학습 대응 버전 (SB3 호환) ===

import gym
import numpy as np
from gym import spaces
from utils.indicators import add_indicators
from utils.data_loader import load_ohlcv_csv

class TradingEnv(gym.Env):
    def __init__(self, data=None, window_size=30, data_path=None, initial_balance=10000):
        super(TradingEnv, self).__init__()

        if data is not None:
            self.data = data
            self.original_df = None
        elif data_path is not None:
            raw = load_ohlcv_csv(data_path, normalize=True)
            self.original_df = load_ohlcv_csv(data_path, normalize=False)
            self.data = add_indicators(raw).values
        else:
            self.data = self._load_dummy_data()
            self.original_df = None

        self.window_size = window_size
        self.initial_balance = initial_balance
        self.feature_dim = self.data.shape[1]
        self.max_step = len(self.data) - 1

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.window_size, self.feature_dim),
            dtype=np.float32
        )
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

        self._init_account_state()

    def _init_account_state(self):
        self.balance = self.initial_balance
        self.position = 0.0
        self.entry_price = 0.0
        self.current_step = self.window_size
        self.holding_time = 0
        self.holding_times = []
        self.trade_count = 0
        self.realized_pnls = []
        self.pnl_curve = []
        self.position_value = 0.0

    def reset(self):
        self._init_account_state()
        return self._get_observation()

    def step(self, action):
        action = float(np.clip(action, -1.0, 1.0))
        done = self.current_step >= self.max_step
        price = self._get_price()

        reward = self._calculate_bidirectional_reward(action, price)
        self.pnl_curve.append(self.balance - self.initial_balance)

        self.current_step += 1
        info = {
            "balance": self.balance,
            "position": self.position,
            "entry_price": self.entry_price,
            "trade_count": self.trade_count
        }

        return self._get_observation(), reward, done, info

    def _get_price(self):
        if self.original_df is not None:
            return self.original_df.iloc[self.current_step]['close']
        else:
            return self.data[self.current_step][3]  # close index

    def _calculate_bidirectional_reward(self, action_ratio, price):
        reward = 0.0
        epsilon = 0.05

        if abs(self.position) < 1e-5 and abs(action_ratio) > epsilon:
            position_size = self.balance * 0.1
            self.position = (position_size / price) * action_ratio
            self.entry_price = price
            self.position_value = position_size
            reward = 0.0
            self.holding_time = 0

        elif abs(self.position) > 1e-5 and abs(action_ratio) < epsilon:
            pnl = (price - self.entry_price) * self.position
            self.balance += pnl
            self.realized_pnls.append(self.balance - self.initial_balance)
            reward = self._normalize_reward(pnl / self.initial_balance)

            self.holding_times.append(self.holding_time)
            self.trade_count += 1

            self.position = 0.0
            self.entry_price = 0.0
            self.position_value = 0.0
            self.holding_time = 0

        elif abs(self.position) > 1e-5:
            holding_penalty = -0.001 * abs(self.position)
            reward = self._normalize_reward(holding_penalty)
            self.holding_time += 1

        return reward

    def _normalize_reward(self, reward, clip=True, max_abs=0.1):
        return np.clip(reward, -max_abs, max_abs) if clip else np.tanh(reward / max_abs)

    def _get_observation(self):
        return self.data[self.current_step - self.window_size : self.current_step]

    def get_realized_pnl_curve(self):
        return self.realized_pnls

    def get_full_pnl_curve(self):
        return self.pnl_curve

    def render(self, mode="human"):
        print(f"[Step {self.current_step}] Bal: {self.balance:.2f} | Pos: {self.position:.4f} | Entry: {self.entry_price:.2f}")

    def _load_dummy_data(self):
        dummy = np.random.rand(1000, 6)
        return dummy.astype(np.float32)
