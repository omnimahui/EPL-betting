"""
US-006: Gym-compatible RL environment for EPL match outcome prediction.

Framing:
  - State  : feature vector for the next match in the sequence
  - Action : predicted outcome — 0=Home Win, 1=Draw, 2=Away Win
  - Reward : negative log loss of predicted probability distribution
             vs true outcome (asymmetric: confident wrong = large negative)
  - Episode: one full season of matches presented in chronological order

The agent must output a probability distribution (softmax) over 3 classes.
The environment wraps the action index back to a one-hot and computes reward.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces


N_ACTIONS = 3   # Home Win, Draw, Away Win
OUTCOME_NAMES = {0: "Home Win", 1: "Draw", 2: "Away Win"}


class MatchPredictionEnv(gym.Env):
    """
    Sequential match prediction environment.

    Parameters
    ----------
    features : np.ndarray, shape (n_matches, n_features)
        Scaled feature matrix, one row per match.
    labels : np.ndarray, shape (n_matches,)
        Integer labels: 0=Home Win, 1=Draw, 2=Away Win.
    match_ids : list[int], optional
        Match IDs for logging.
    """

    metadata = {"render_modes": []}

    def __init__(self, features: np.ndarray, labels: np.ndarray,
                 match_ids: list | None = None,
                 episode_length: int | None = None):
        super().__init__()

        assert len(features) == len(labels), "features and labels must have same length"
        assert features.ndim == 2, "features must be 2D array"

        self.features = features.astype(np.float32)
        self.labels = labels.astype(np.int64)
        self.match_ids = match_ids or list(range(len(labels)))
        # Shorter episodes reduce GAE variance; None = full dataset
        self.episode_length = episode_length or len(labels)

        n_features = features.shape[1]

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(n_features,), dtype=np.float32
        )
        # Action = discrete class prediction
        self.action_space = spaces.Discrete(N_ACTIONS)

        self._idx = 0
        self._episode_rewards: list[float] = []

    # ------------------------------------------------------------------
    # Core Gym interface
    # ------------------------------------------------------------------

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        # Start at a random offset so each episode sees a different window
        max_start = max(0, len(self.labels) - self.episode_length)
        self._start = int(np.random.randint(0, max_start + 1)) if max_start > 0 else 0
        self._idx = self._start
        self._step = 0
        self._episode_rewards = []
        obs = self._get_obs()
        return obs, {}

    def step(self, action: int):
        assert 0 <= action < N_ACTIONS, f"Invalid action {action}"

        true_label = int(self.labels[self._idx])

        # Reward: negative log loss using action as a one-hot prediction.
        # The policy network outputs true probabilities — here action is the
        # argmax prediction used for reward shaping in the env step.
        # Actual log-loss reward is computed in the PPO training loop using
        # the full softmax distribution (see src/models/rl_agent.py).
        reward = 1.0 if action == true_label else -1.0

        self._episode_rewards.append(reward)
        self._idx += 1
        self._step += 1

        terminated = (self._step >= self.episode_length) or (self._idx >= len(self.labels))
        truncated = False

        obs = self._get_obs() if not terminated else np.zeros(
            self.observation_space.shape, dtype=np.float32)
        info = {
            "match_id": self.match_ids[self._idx - 1],
            "true_label": true_label,
            "predicted": action,
            "correct": action == true_label,
        }

        return obs, reward, terminated, truncated, info

    def compute_log_loss_reward(self, probs: np.ndarray, true_label: int) -> float:
        """
        Asymmetric reward: negative log loss of the predicted probability for
        the true outcome. Called externally by the PPO training loop.

        reward = log(p_true)  — ranges from 0 (perfect) to -inf (wrong + confident)
        Clipped at -5 to avoid exploding gradients.
        """
        p_true = float(np.clip(probs[true_label], 1e-7, 1.0))
        return float(np.clip(np.log(p_true), -5.0, 0.0))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_obs(self) -> np.ndarray:
        if self._idx >= len(self.features) or self._step >= self.episode_length:
            return np.zeros(self.observation_space.shape, dtype=np.float32)
        obs = self.features[self._idx].copy()
        # Replace NaNs with 0 (mean after StandardScaler)
        obs = np.nan_to_num(obs, nan=0.0)
        return obs

    def current_match_id(self) -> int:
        return self.match_ids[self._idx] if self._idx < len(self.match_ids) else -1

    def episode_accuracy(self) -> float:
        if not self._episode_rewards:
            return 0.0
        return sum(1 for r in self._episode_rewards if r > 0) / len(self._episode_rewards)

    def __len__(self) -> int:
        return len(self.labels)
