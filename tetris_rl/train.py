#!/usr/bin/env python3
"""Single-file-style training entry for ALE/Tetris-v5: REINFORCE, PPO, GRPO.

Run from repo root: python -m tetris_rl.train --algo ppo --obs-mode feature ...
"""

from __future__ import annotations

import argparse
import time
from collections import deque
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box, Discrete
import torch
import torch.nn as nn
import torch.optim as optim

from tetris_rl.envs import atari_unwrapped, make_single_tetris_env, make_vec_tetris
from tetris_rl.networks import ActorCritic, ActorOnly


def _discrete_action_n(space: gym.Space[Any]) -> int:
    """Narrow Gymnasium Space to Discrete so Pylance sees .n (vector env stubs use bare Space)."""
    if not isinstance(space, Discrete):
        raise TypeError(f"expected Discrete action space, got {type(space).__name__}")
    return int(space.n)


def _box_obs_shape(space: gym.Space[Any]) -> tuple[int, ...]:
    """Narrow to Box and return a concrete shape tuple (Box.shape is Optional in types)."""
    if not isinstance(space, Box):
        raise TypeError(f"expected Box observation space, got {type(space).__name__}")
    if space.shape is None:
        raise TypeError("Box observation space has no shape")
    return tuple(int(x) for x in space.shape)


def _feature_dim_from_obs_space(space: gym.Space[Any]) -> int:
    return int(np.prod(_box_obs_shape(space)))


def parse_args():
    """CLI hyperparameters; defaults follow common on-policy Atari recipes where noted."""
    p = argparse.ArgumentParser()
    p.add_argument("--exp-name", type=str, default="tetris_rl")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--torch-deterministic", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--cuda", action="store_true", default=False)
    p.add_argument("--track", action="store_true", help="启用 Weights & Biases")
    p.add_argument("--wandb-project", type=str, default="tetris-rl")
    p.add_argument("--wandb-entity", type=str, default=None)
    p.add_argument("--total-timesteps", type=int, default=500_000)
    p.add_argument("--learning-rate", type=float, default=2.5e-4)
    p.add_argument("--num-envs", type=int, default=4)
    p.add_argument("--num-steps", type=int, default=128)
    p.add_argument("--num-minibatches", type=int, default=4)
    p.add_argument("--update-epochs", type=int, default=4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.1)
    p.add_argument("--norm-adv", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--target-kl", type=float, default=None)
    p.add_argument("--algo", type=str, default="ppo", choices=["ppo", "reinforce", "grpo"])
    p.add_argument("--arch", type=str, default="deep_mlp", choices=["shallow_mlp", "deep_mlp", "transformer"])
    p.add_argument("--obs-mode", type=str, default="feature", choices=["pixel", "feature"])
    p.add_argument("--reward-mode", type=str, default="dense", choices=["sparse", "dense", "hybrid"])
    p.add_argument("--frame-stack", type=int, default=4)
    p.add_argument("--frameskip", type=int, default=4)
    p.add_argument("--grpo-group-size", type=int, default=4)
    p.add_argument("--grpo-clip", type=float, default=0.2)
    return p.parse_args()


def set_seed(seed: int, torch_deterministic: bool):
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = torch_deterministic


def log_episode_stats_vec(
    infos: dict[str, Any],
    returns_deque: deque,
    lengths_deque: deque,
    writer,
    global_step: int,
):
    """Handle both vector-env (batched info + _episode mask) and single-env RecordEpisodeStatistics."""
    if "episode" not in infos:
        return
    ep = infos["episode"]
    if isinstance(ep["r"], np.ndarray):
        mask = infos.get("_episode")
        if mask is None:
            return
        for i, m in enumerate(mask):
            if m:
                returns_deque.append(float(ep["r"][i]))
                lengths_deque.append(int(ep["l"][i]))
                if writer is not None:
                    writer.log(
                        {"charts/episodic_return": float(ep["r"][i]), "charts/episodic_length": int(ep["l"][i])},
                        step=global_step,
                    )
    else:
        returns_deque.append(float(ep["r"]))
        lengths_deque.append(int(ep["l"]))
        if writer is not None:
            writer.log(
                {"charts/episodic_return": float(ep["r"]), "charts/episodic_length": int(ep["l"])},
                step=global_step,
            )


def train_ppo(args, run_name: str):
    """Vectorized PPO with GAE-Lambda, clipped surrogate, and value-function loss."""
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    set_seed(args.seed, args.torch_deterministic)

    envs = make_vec_tetris(
        args.num_envs,
        args.seed,
        obs_mode=args.obs_mode,
        reward_mode=args.reward_mode,
        frame_stack=args.frame_stack,
        frameskip=args.frameskip,
    )
    agent = ActorCritic(
        obs_mode=args.obs_mode,
        arch=args.arch,
        num_actions=_discrete_action_n(envs.single_action_space),
        frame_stack=args.frame_stack,
        feature_dim=_feature_dim_from_obs_space(envs.single_observation_space),
    ).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    writer = None
    if args.track:
        import wandb

        writer = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            sync_tensorboard=False,
            name=run_name,
            save_code=True,
            config=vars(args),
        )

    obs_shape = _box_obs_shape(envs.single_observation_space)
    obs_buf = torch.zeros((args.num_steps, args.num_envs) + obs_shape, dtype=torch.uint8, device=device)
    actions = torch.zeros((args.num_steps, args.num_envs), dtype=torch.long, device=device)
    logprobs = torch.zeros((args.num_steps, args.num_envs), device=device)
    rewards = torch.zeros((args.num_steps, args.num_envs), device=device)
    dones = torch.zeros((args.num_steps, args.num_envs), device=device)
    values = torch.zeros((args.num_steps, args.num_envs), device=device)

    global_step = 0
    t_begin = time.time()
    returns_deque: deque[float] = deque(maxlen=50)
    lengths_deque: deque[int] = deque(maxlen=50)
    next_obs, info = envs.reset(seed=args.seed)
    next_done = torch.zeros(args.num_envs, device=device)

    batch_size = args.num_steps * args.num_envs
    minibatch_size = batch_size // args.num_minibatches
    num_updates = args.total_timesteps // batch_size

    last_pg_loss = torch.zeros(1)
    last_v_loss = torch.zeros(1)
    last_entropy = torch.zeros(1)

    for update in range(1, num_updates + 1):
        # Collect one rollout of length num_steps across num_envs workers.
        for t in range(args.num_steps):
            global_step += args.num_envs
            o = torch.as_tensor(next_obs, device=device, dtype=torch.uint8)
            with torch.no_grad():
                action, logp, entropy, value = agent.act(o)

            obs_buf[t] = o
            actions[t] = action
            logprobs[t] = logp
            next_obs, reward, term, trunc, infos = envs.step(action.cpu().numpy())
            done = np.logical_or(term, trunc)
            rewards[t] = torch.as_tensor(reward, device=device, dtype=torch.float32)
            next_done = torch.as_tensor(done, device=device, dtype=torch.float32)
            dones[t] = next_done
            values[t] = value
            log_episode_stats_vec(infos, returns_deque, lengths_deque, writer, global_step)

        with torch.no_grad():
            o_last = torch.as_tensor(next_obs, device=device, dtype=torch.uint8)
            _, next_val = agent.forward(o_last)
            # GAE backwards through the rollout (Schulman et al.; same structure as CleanRL).
            advantages = torch.zeros_like(rewards, device=device)
            lastgaelam = torch.zeros(args.num_envs, device=device)
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    next_nonterminal = 1.0 - next_done
                    next_v = next_val
                else:
                    next_nonterminal = 1.0 - dones[t + 1]
                    next_v = values[t + 1]
                delta = rewards[t] + args.gamma * next_v * next_nonterminal - values[t]
                lastgaelam = delta + args.gamma * args.gae_lambda * next_nonterminal * lastgaelam
                advantages[t] = lastgaelam
            returns = advantages + values

        flat_obs = obs_buf.reshape((-1,) + obs_shape)
        flat_act = actions.reshape(-1)
        flat_logp = logprobs.reshape(-1)
        flat_adv = advantages.reshape(-1)
        flat_ret = returns.reshape(-1)
        flat_val = values.reshape(-1)

        b_inds = np.arange(batch_size)
        clipfracs = []
        # Multiple SGD passes over shuffled minibatches (PPO-style).
        for _epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for mb_start in range(0, batch_size, minibatch_size):
                end = mb_start + minibatch_size
                mb = b_inds[mb_start:end]
                mb_obs = flat_obs[mb]
                mb_act = flat_act[mb]
                mb_logp = flat_logp[mb]
                mb_adv = flat_adv[mb]
                mb_ret = flat_ret[mb]
                if args.norm_adv:
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                probs, new_val = agent.forward(mb_obs)
                new_logp = probs.log_prob(mb_act)
                entropy = probs.entropy().mean()
                logratio = new_logp - mb_logp
                ratio = logratio.exp()
                clipfracs.append(((ratio - 1.0).abs() > args.clip_coef).float().mean().item())
                pg1 = -mb_adv * ratio
                pg2 = -mb_adv * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss = 0.5 * ((new_val - mb_ret) ** 2).mean()
                loss = pg_loss - args.ent_coef * entropy + args.vf_coef * v_loss
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()
                last_pg_loss, last_v_loss, last_entropy = pg_loss, v_loss, entropy

        n_eps = len(returns_deque)
        mean_ret = float(np.mean(returns_deque)) if returns_deque else float("nan")
        elapsed = max(time.time() - t_begin, 1e-6)
        sps = global_step / elapsed
        if writer and update % 10 == 0:
            log_dict = {
                "loss/policy": last_pg_loss.item(),
                "loss/value": last_v_loss.item(),
                "loss/entropy": last_entropy.item(),
                "charts/clipfrac": np.mean(clipfracs) if clipfracs else 0.0,
                "charts/SPS": sps,
                "charts/n_completed_episodes": n_eps,
                "charts/rollout_reward_mean": rewards.mean().item(),
            }
            if not np.isnan(mean_ret):
                log_dict["charts/mean_return"] = mean_ret
            writer.log(log_dict, step=global_step)
        ret_msg = f"{mean_ret:.2f}" if not np.isnan(mean_ret) else "n/a"
        print(
            f"[PPO] {update}/{num_updates} step {global_step} "
            f"ep_ret({n_eps})={ret_msg} rollout_r_mean={rewards.mean().item():.4f} SPS={sps:.1f}"
        )

    envs.close()
    if writer is not None:
        writer.finish()


def train_reinforce(args, run_name: str):
    """Monte-Carlo returns over a fixed rollout horizon; no critic. Adv = normalized returns."""
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    set_seed(args.seed, args.torch_deterministic)
    envs = make_vec_tetris(
        args.num_envs,
        args.seed,
        obs_mode=args.obs_mode,
        reward_mode=args.reward_mode,
        frame_stack=args.frame_stack,
        frameskip=args.frameskip,
    )
    policy = ActorOnly(
        obs_mode=args.obs_mode,
        arch=args.arch,
        num_actions=_discrete_action_n(envs.single_action_space),
        frame_stack=args.frame_stack,
        feature_dim=_feature_dim_from_obs_space(envs.single_observation_space),
    ).to(device)
    optimizer = optim.Adam(policy.parameters(), lr=args.learning_rate, eps=1e-5)
    writer = None
    if args.track:
        import wandb

        writer = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=run_name,
            config=vars(args),
        )

    obs_shape = _box_obs_shape(envs.single_observation_space)
    obs_buf = torch.zeros((args.num_steps, args.num_envs) + obs_shape, dtype=torch.uint8, device=device)
    actions = torch.zeros((args.num_steps, args.num_envs), dtype=torch.long, device=device)
    logprobs = torch.zeros((args.num_steps, args.num_envs), device=device)
    rewards = torch.zeros((args.num_steps, args.num_envs), device=device)
    dones = torch.zeros((args.num_steps, args.num_envs), device=device)

    global_step = 0
    returns_deque: deque[float] = deque(maxlen=50)
    lengths_deque: deque[int] = deque(maxlen=50)
    next_obs, _ = envs.reset(seed=args.seed)
    batch_size = args.num_steps * args.num_envs
    num_updates = args.total_timesteps // batch_size

    for update in range(1, num_updates + 1):
        for t in range(args.num_steps):
            global_step += args.num_envs
            o = torch.as_tensor(next_obs, device=device, dtype=torch.uint8)
            with torch.no_grad():
                act, logp, _ = policy.act(o)
            obs_buf[t] = o
            actions[t] = act
            logprobs[t] = logp
            next_obs, reward, term, trunc, infos = envs.step(act.cpu().numpy())
            done = np.logical_or(term, trunc)
            rewards[t] = torch.as_tensor(reward, device=device, dtype=torch.float32)
            dones[t] = torch.as_tensor(done, device=device, dtype=torch.float32)
            log_episode_stats_vec(infos, returns_deque, lengths_deque, writer, global_step)

        with torch.no_grad():
            ret = torch.zeros_like(rewards)
            Gt = torch.zeros(args.num_envs, device=device)
            for t in reversed(range(args.num_steps)):
                # Back up MC return; episode boundary masks future rewards within the chunk.
                Gt = rewards[t] + args.gamma * Gt * (1.0 - dones[t])
                ret[t] = Gt

        b_obs = obs_buf.reshape((-1,) + obs_shape)
        b_act = actions.reshape(-1)
        b_logp = logprobs.reshape(-1)
        b_ret = ret.reshape(-1)
        adv = (b_ret - b_ret.mean()) / (b_ret.std() + 1e-8)
        dist = policy.forward(b_obs)
        new_logp = dist.log_prob(b_act)
        loss = -(new_logp * adv).mean() - args.ent_coef * dist.entropy().mean()
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), args.max_grad_norm)
        optimizer.step()

        mean_ret = float(np.mean(returns_deque)) if returns_deque else 0.0
        if writer is not None and update % 10 == 0:
            writer.log({"loss/reinforce": loss.item(), "charts/mean_return": mean_ret}, step=global_step)
        print(f"[REINFORCE] {update}/{num_updates} step {global_step} mean_ret {mean_ret:.2f}")

    envs.close()
    if writer is not None:
        writer.finish()


def train_grpo(args, run_name: str):
    """GRPO-style grouping: G actions from the same ALE state via clone_state/restore_state.

    RAM-only: FrameStack and other temporal wrappers are incompatible with ALE state restore.
    """
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    set_seed(args.seed, args.torch_deterministic)

    env = make_single_tetris_env(
        args.seed,
        obs_mode="feature",
        reward_mode=args.reward_mode,
        frame_stack=1,
        frameskip=args.frameskip,
    )
    env = gym.wrappers.RecordEpisodeStatistics(env)
    # AtariEnv exposes clone_state; static Env type does not — use Any for ALE calls.
    core: Any = atari_unwrapped(env)

    policy = ActorOnly(
        obs_mode="feature",
        arch=args.arch,
        num_actions=_discrete_action_n(env.action_space),
        frame_stack=1,
        feature_dim=_feature_dim_from_obs_space(env.observation_space),
    ).to(device)
    optimizer = optim.Adam(policy.parameters(), lr=args.learning_rate, eps=1e-5)
    writer = None
    if args.track:
        import wandb

        writer = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=run_name,
            config={**vars(args), "obs_mode": "feature"},
        )

    G = args.grpo_group_size
    batch_size = args.num_steps * G
    num_updates = args.total_timesteps // args.num_steps
    global_step = 0
    returns_deque: deque[float] = deque(maxlen=50)
    obs, _ = env.reset(seed=args.seed)
    last_loss = torch.zeros(1)

    for update in range(1, num_updates + 1):
        mb_obs, mb_act, mb_logp_old, mb_adv = [], [], [], []
        for _ in range(args.num_steps):
            global_step += 1
            o_t = torch.as_tensor(obs, device=device, dtype=torch.uint8).unsqueeze(0)
            state = core.clone_state(include_rng=True)
            rews_g, logps_g, acts_g = [], [], []
            with torch.no_grad():
                for _g in range(G):
                    # Imagined rollouts: rewind emulator, sample branch action, one env step.
                    core.restore_state(state)
                    dist = policy(o_t)
                    a = dist.sample()
                    lp = dist.log_prob(a)
                    _, r, _, _, _ = env.step(int(a.item()))
                    rews_g.append(r)
                    logps_g.append(lp.squeeze(0))
                    acts_g.append(a.squeeze(0))
            core.restore_state(state)
            with torch.no_grad():
                dist = policy(o_t)
                a_main = dist.sample()
            # Actual trajectory continues from the same state with one stochastic action.
            obs, _, term, trunc, infos = env.step(int(a_main.item()))
            if term or trunc:
                obs, _ = env.reset()

            r_g = torch.as_tensor(rews_g, device=device, dtype=torch.float32)
            std = r_g.std()
            std = torch.where(std < 1e-8, torch.ones_like(std), std)
            # Group baseline: mean/std over G rewards at this state (DeepSeekMath-style GRPO).
            adv = (r_g - r_g.mean()) / std
            for g in range(G):
                mb_obs.append(o_t.squeeze(0).detach())
                mb_act.append(acts_g[g].detach())
                mb_logp_old.append(logps_g[g].detach())
                mb_adv.append(adv[g])

            if "episode" in infos:
                returns_deque.append(float(infos["episode"]["r"]))
                if writer is not None:
                    writer.log({"charts/episodic_return": float(infos["episode"]["r"])}, step=global_step)

        b_obs = torch.stack(mb_obs)
        b_act = torch.stack(mb_act)
        b_logp_old = torch.stack(mb_logp_old)
        b_adv = torch.stack(mb_adv)

        b_inds = np.arange(batch_size)
        mb_sz = max(1, batch_size // args.num_minibatches)
        for _ep in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for mb_start in range(0, batch_size, mb_sz):
                sl = b_inds[mb_start : mb_start + mb_sz]
                dist = policy(b_obs[sl])
                new_logp = dist.log_prob(b_act[sl])
                ratio = (new_logp - b_logp_old[sl]).exp()
                surr1 = ratio * b_adv[sl]
                surr2 = torch.clamp(ratio, 1 - args.grpo_clip, 1 + args.grpo_clip) * b_adv[sl]
                loss = -torch.min(surr1, surr2).mean() - args.ent_coef * dist.entropy().mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), args.max_grad_norm)
                optimizer.step()
                last_loss = loss

        mean_ret = float(np.mean(returns_deque)) if returns_deque else 0.0
        if writer is not None and update % 5 == 0:
            writer.log({"loss/grpo": last_loss.item(), "charts/mean_return": mean_ret}, step=global_step)
        print(f"[GRPO] {update}/{num_updates} step {global_step} mean_ret {mean_ret:.2f}")

    env.close()
    if writer is not None:
        writer.finish()


def main():
    """Dispatch by --algo; GRPO forces RAM observations for clone_state correctness."""
    args = parse_args()
    if args.frame_stack < 1:
        raise ValueError("--frame-stack must be >= 1")
    if args.algo == "grpo":
        if args.obs_mode != "feature":
            print("注意：GRPO 强制使用 feature/RAM 观测（与 ALE clone_state 兼容）。")
        args.obs_mode = "feature"
    run_name = f"{args.exp_name}__{args.algo}__{args.arch}__{args.seed}__{int(time.time())}"
    if args.algo == "ppo":
        train_ppo(args, run_name)
    elif args.algo == "reinforce":
        train_reinforce(args, run_name)
    else:
        train_grpo(args, run_name)


if __name__ == "__main__":
    main()
