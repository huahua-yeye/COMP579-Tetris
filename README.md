# Tetris RL (ALE / Gymnasium)

Experimental reinforcement learning code for **Atari Tetris** using the standard benchmark environment **`ALE/Tetris-v5`** via [Gymnasium](https://gymnasium.farama.org/) and [ALE / ale-py](https://github.com/Farama-Foundation/Arcade-Learning-Environment).

Supports **PPO**, **REINFORCE**, and **GRPO**-style training with multiple backbone options (MLP / Transformer) and reward-shaping ablations.

---

## Requirements

- Python **3.10+** (tested on 3.12)
- ROMs for Atari games must be available to ALE (see [ale-py ROMs](https://github.com/Farama-Foundation/ale-py#rom-management))
- Optional: **CUDA** PyTorch build for GPU training
- Optional: [Weights & Biases](https://wandb.ai/) account for `--track`

---

## Installation

```bash
git clone <your-remote-url> Tetris
cd Tetris
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Verify ALE can load Tetris:

```bash
python -c "import gymnasium as gym, ale_py; gym.register_envs(ale_py); gym.make('ALE/Tetris-v5').reset(); print('ok')"
```

---

## Quick start

From the **repository root** (the directory that contains `tetris_rl/`):

```bash
python -m tetris_rl.train --algo ppo --obs-mode feature --arch deep_mlp --total-timesteps 500000 --num-envs 4
```

Useful flags:

| Flag | Description |
|------|-------------|
| `--algo` | `ppo` \| `reinforce` \| `grpo` |
| `--obs-mode` | `pixel` (frame stack + CNN) \| `feature` (128-byte RAM) |
| `--reward-mode` | `sparse` \| `dense` (default) \| `hybrid` |
| `--arch` | `shallow_mlp` \| `deep_mlp` \| `transformer` |
| `--cuda` | Use GPU if PyTorch CUDA is installed |
| `--track` | Log to Weights & Biases (`--wandb-project`, `--wandb-entity`) |

Full CLI:

```bash
python -m tetris_rl.train --help
```

---

## Project layout

```
Tetris/
├── tetris_rl/
│   ├── __init__.py
│   ├── envs.py       # ALE Tetris factories, reward shaping, wrappers
│   ├── networks.py   # NatureCNN, MLP / Transformer backbones, ActorCritic
│   └── train.py      # Training entry (PPO / REINFORCE / GRPO)
├── requirements.txt
├── pyrightconfig.json
└── README.md
```

---

## Algorithms (short notes)

- **PPO**: Vectorized environments, GAE(λ), clipped surrogate objective, value loss. Defaults align with common on-policy Atari recipes (`--clip-coef`, `--gae-lambda`, etc.).
- **REINFORCE**: Monte Carlo returns over a fixed rollout horizon; no critic.
- **GRPO**: Groups multiple actions from the **same** emulator state using ALE `clone_state` / `restore_state`. Implemented for **`--obs-mode feature` (RAM)** only, because frame-stack history is not restored by `clone_state`.

---

## Logging

- Console prints `ep_ret`, `rollout_r_mean`, and `SPS` (steps per second).
- With `--track`, metrics go to W&B (`loss/*`, `charts/*`).

Default **`dense`** adds per-step shaping (column height / holes on pixels; RAM proxy on feature obs) so `rollout_r_mean` is usually non-zero. Use **`sparse`** for the raw ALE score only, or **`hybrid`** for line-clear bonus + bumpiness (see `tetris_rl/envs.py`).

---

## Development (Pylance / Pyright)

- `pyrightconfig.json` pins the project venv (e.g. `.venv-wsl`).
- If you use **WSL**, open the folder in the **WSL** remote session and select the venv interpreter so `torch` resolves correctly.

---

## 中文简要说明

本仓库在 **ALE Tetris** 上实现 **PPO / REINFORCE / GRPO** 与多种网络结构，用于实验与消融。训练入口为 **`python -m tetris_rl.train`**，须在含有 `tetris_rl` 的**项目根目录**执行。GRPO 因 `clone_state` 限制默认使用 **RAM（feature）** 观测。推送前请确认未提交 `wandb/`、虚拟环境或大文件；已提供 **`.gitignore`**。

---

## License

Specify your license in a `LICENSE` file (e.g. MIT) before publishing, if applicable.
