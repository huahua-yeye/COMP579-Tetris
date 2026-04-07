"""Environment factory for ALE/Tetris-v5: wrappers, reward shaping, grayscale board heuristics.

Pixel pipeline: grayscale -> (optional shaping) -> resize 84x84 -> frame stack.
Feature pipeline: 128-byte RAM vector -> (optional shaping); no spatial resize.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import ale_py
import gymnasium as gym
import numpy as np
from gymnasium.wrappers import FrameStackObservation
from gymnasium.wrappers.vector import RecordEpisodeStatistics

gym.register_envs(ale_py)


@dataclass
class BoardHeuristics:
    """Scalar summaries used for dense / hybrid reward shaping on pixel obs."""

    column_height_sum: float
    bumpiness: float
    n_holes: float


def compute_board_heuristics(gray: np.ndarray) -> BoardHeuristics:
    """Rough column heights, bumpiness, and hole count from a full grayscale frame (tunable ROI)."""
    if gray.ndim != 2:
        raise ValueError("expected grayscale (H, W)")
    h, w = gray.shape
    # Empirical crop for the playfield; tune against rgb_array renders if needed.
    y0, y1 = int(h * 0.20), int(h * 0.93)
    x0, x1 = int(w * 0.05), int(w * 0.95)
    roi = gray[y0:y1, x0:x1]
    rh, rw = roi.shape
    thr = float(np.percentile(roi, 35))
    heights = np.zeros(rw, dtype=np.float32)
    for col in range(rw):
        col_pixels = roi[:, col]
        idx = rh - 1
        # Scan upward from bottom to first bright pixel = occupied stack height.
        while idx >= 0 and col_pixels[idx] < thr:
            idx -= 1
        heights[col] = float(rh - 1 - idx) if idx >= 0 else 0.0
    bumpiness = float(np.sum(np.abs(heights[1:] - heights[:-1])))
    holes = 0.0
    for col in range(rw):
        filled = False
        for row in range(rh):
            if roi[row, col] >= thr:
                filled = True
            elif filled:
                holes += 1.0
    return BoardHeuristics(
        column_height_sum=float(np.sum(heights)),
        bumpiness=bumpiness,
        n_holes=holes,
    )


def _resize_nn(gray: np.ndarray, out_hw: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbor resize (NumPy only; avoids gymnasium ResizeObservation -> OpenCV)."""
    out_h, out_w = out_hw
    in_h, in_w = gray.shape
    yi = (np.arange(out_h, dtype=np.float64) * in_h / out_h).astype(np.intp).clip(0, in_h - 1)
    xi = (np.arange(out_w, dtype=np.float64) * in_w / out_w).astype(np.intp).clip(0, in_w - 1)
    return gray[yi[:, None], xi[None, :]].astype(np.uint8, copy=False)


class ResizeObservationNN(gym.ObservationWrapper):
    """Downscales 210x160 grayscale to e.g. 84x84 for the Nature CNN."""

    def __init__(self, env: gym.Env, shape: tuple[int, int]):
        super().__init__(env)
        self.shape = shape
        h, w = shape
        self.observation_space = gym.spaces.Box(low=0, high=255, shape=(h, w), dtype=np.uint8)

    def observation(self, observation):
        return _resize_nn(observation, self.shape)


class RewardShapingWrapper(gym.Wrapper):
    """Adds shaping on top of the raw ALE reward.

    Pixel: uses compute_board_heuristics on the *pre-resize* grayscale (210x160).
    Feature: weak RAM-based proxy (std); swap for hand-crafted RAM decoding for papers.
    """

    def __init__(
        self,
        env: gym.Env,
        mode: str,
        obs_kind: str,
        *,
        dense_height_coef: float = 0.01,
        dense_hole_coef: float = 0.05,
        hybrid_line_bonus: float = 100.0,
        hybrid_death_penalty: float = 10.0,
        hybrid_bump_coef: float = 0.05,
    ):
        super().__init__(env)
        if mode not in {"sparse", "dense", "hybrid"}:
            raise ValueError(mode)
        self.mode = mode
        self.obs_kind = obs_kind
        self.dense_height_coef = dense_height_coef
        self.dense_hole_coef = dense_hole_coef
        self.hybrid_line_bonus = hybrid_line_bonus
        self.hybrid_death_penalty = hybrid_death_penalty
        self.hybrid_bump_coef = hybrid_bump_coef

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        shaped = float(reward)
        if self.mode == "sparse":
            return obs, shaped, terminated, truncated, info

        if self.obs_kind == "pixel":
            g = obs if obs.ndim == 2 else np.asarray(obs, dtype=np.uint8).mean(axis=-1)
            hstats = compute_board_heuristics(g)
            if self.mode == "dense":
                shaped += -self.dense_height_coef * hstats.column_height_sum
                shaped += -self.dense_hole_coef * hstats.n_holes
            else:  # hybrid: line-clear bonus + bumpiness penalty + terminal penalty
                if float(reward) > 0:
                    shaped += self.hybrid_line_bonus
                shaped += -self.hybrid_bump_coef * hstats.bumpiness
                if terminated or truncated:
                    shaped -= self.hybrid_death_penalty
        else:
            ram = np.asarray(obs, dtype=np.float32).ravel()
            ram_std = float(np.std(ram))
            if self.mode == "dense":
                shaped += -0.001 * ram_std
            else:
                if float(reward) > 0:
                    shaped += self.hybrid_line_bonus
                shaped += -0.01 * ram_std
                if terminated or truncated:
                    shaped -= self.hybrid_death_penalty

        return obs, shaped, terminated, truncated, info


def make_single_tetris_env(
    seed: int,
    *,
    obs_mode: str,
    reward_mode: str,
    frame_stack: int,
    full_action_space: bool = False,
    frameskip: int = 4,
) -> gym.Env:
    """Build one Gymnasium env. obs_mode: \"pixel\" (stacked 84x84) or \"feature\" (128-D RAM)."""
    if obs_mode == "pixel":
        env = gym.make(
            "ALE/Tetris-v5",
            obs_type="grayscale",
            frameskip=frameskip,
            repeat_action_probability=0.0,
            full_action_space=full_action_space,
        )
        env = RewardShapingWrapper(
            env, reward_mode, obs_kind="pixel",
        )
        env = ResizeObservationNN(env, (84, 84))
        env = FrameStackObservation(env, stack_size=frame_stack)
    elif obs_mode == "feature":
        env = gym.make(
            "ALE/Tetris-v5",
            obs_type="ram",
            frameskip=frameskip,
            repeat_action_probability=0.0,
            full_action_space=full_action_space,
        )
        env = RewardShapingWrapper(
            env, reward_mode, obs_kind="feature",
        )
    else:
        raise ValueError(obs_mode)

    env.reset(seed=seed)
    env.action_space.seed(seed)
    return env


def make_vec_tetris(
    num_envs: int,
    base_seed: int,
    *,
    obs_mode: str,
    reward_mode: str,
    frame_stack: int,
    full_action_space: bool = False,
    frameskip: int = 4,
) -> gym.vector.VectorEnv:
    makers: list[Callable[[], gym.Env]] = []
    for i in range(num_envs):
        s = base_seed + i * 1000

        # Default-arg trick: bind seed per factory so closures do not alias `s`.
        def thunk(si=s):
            return make_single_tetris_env(
                si,
                obs_mode=obs_mode,
                reward_mode=reward_mode,
                frame_stack=frame_stack,
                full_action_space=full_action_space,
                frameskip=frameskip,
            )

        makers.append(thunk)

    vec = gym.vector.SyncVectorEnv(makers)
    vec = RecordEpisodeStatistics(vec, buffer_length=100)
    return vec


def atari_unwrapped(env: gym.Env):
    """Return the core ALE `AtariEnv` (must expose clone_state / restore_state for GRPO)."""
    u = env.unwrapped
    if not hasattr(u, "clone_state"):
        raise TypeError("unwrapped env 缺少 clone_state，请检查是否为 ALE AtariEnv")
    return u
