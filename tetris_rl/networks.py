"""Policy architectures: NatureCNN trunk + ShallowMLP / DeepMLP / LightTransformer backbones.

ActorCritic: shared encoder, separate actor and value heads (PPO).
ActorOnly: policy only, reuses ActorCritic internals (REINFORCE, GRPO).
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


def layer_init(layer: nn.Module, std: float = math.sqrt(2), bias_const: float = 0.0):
    """Orthogonal init (common in on-policy Atari code, e.g. CleanRL)."""
    if isinstance(layer, (nn.Linear, nn.Conv2d)):
        torch.nn.init.orthogonal_(layer.weight, std)
        torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class NatureCNN(nn.Module):
    """Nature-DQN-style conv stack; input (B, stack_size, 84, 84) uint8 scaled to [0,1] in encode()."""

    def __init__(self, in_channels: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            layer_init(nn.Conv2d(in_channels, 32, 8, stride=4)),
            nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, 4, stride=2)),
            nn.ReLU(),
            layer_init(nn.Conv2d(64, 64, 3, stride=1)),
            nn.ReLU(),
            nn.Flatten(),
        )
        # Infer flattened dim without hard-coding 3136 etc.
        with torch.inference_mode():
            n_flat = self.net(torch.zeros(1, in_channels, 84, 84)).shape[1]
        self._n_flat = n_flat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ShallowMLP(nn.Module):
    """Two hidden layers (default 64), Tanh activations."""
    def __init__(self, dim_in: int, dim_hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            layer_init(nn.Linear(dim_in, dim_hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(dim_hidden, dim_hidden)),
            nn.Tanh(),
        )
        self.dim_out = dim_hidden

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualMLPBlock(nn.Module):
    """Pre-activation style residual: x + W2(ReLU(W1(x)))."""
    def __init__(self, d: int):
        super().__init__()
        self.fc1 = layer_init(nn.Linear(d, d))
        self.fc2 = layer_init(nn.Linear(d, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.relu(self.fc1(x)))


class DeepMLP(nn.Module):
    """Wider MLP (256) with several residual blocks."""
    def __init__(self, dim_in: int, dim_hidden: int = 256, n_blocks: int = 3):
        super().__init__()
        self.in_proj = layer_init(nn.Linear(dim_in, dim_hidden))
        self.blocks = nn.ModuleList([ResidualMLPBlock(dim_hidden) for _ in range(n_blocks)])
        self.dim_out = dim_hidden

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.in_proj(x))
        for b in self.blocks:
            x = F.relu(b(x))
        return x


class LightTransformer(nn.Module):
    """Small Transformer encoder over patch tokens + learnable CLS readout.

    Pixel: expects CNN-flat vector (B, cnn_flat_dim). Feature: RAM vector split into n_patches.
    """

    def __init__(
        self,
        mode: Literal["pixel", "feature"],
        *,
        cnn_flat_dim: int | None = None,
        feature_dim: int = 128,
        n_patches: int = 16,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
    ):
        super().__init__()
        self.mode = mode
        self.n_patches = n_patches
        self.d_model = d_model
        if mode == "pixel":
            assert cnn_flat_dim is not None
            patch_dim = cnn_flat_dim // n_patches
            if cnn_flat_dim % n_patches != 0:
                # Zero-pad flat features so patch count divides evenly.
                pad = n_patches - (cnn_flat_dim % n_patches)
                self._pad_flat = pad
                cnn_flat_dim += pad
                patch_dim = cnn_flat_dim // n_patches
            else:
                self._pad_flat = 0
            self.patch_dim = patch_dim
            self.patch_proj = nn.Linear(patch_dim, d_model)
        else:
            self._pad_flat = 0
            fd = feature_dim
            if fd % n_patches != 0:
                pad = n_patches - (fd % n_patches)
                fd += pad
                self._pad_feat = pad
            else:
                self._pad_feat = 0
            patch_dim = fd // n_patches
            self.patch_dim = patch_dim
            self.patch_proj = nn.Linear(patch_dim, d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        # CLS token pooled as the backbone embedding (h[:, 0] after encoder).
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.dim_out = d_model

    def _pixel_tokens(self, x: torch.Tensor) -> torch.Tensor:
        if self._pad_flat:
            x = F.pad(x, (0, self._pad_flat))
        b = x.shape[0]
        x = x.view(b, self.n_patches, self.patch_dim)
        return self.patch_proj(x)

    def _feature_tokens(self, x: torch.Tensor) -> torch.Tensor:
        if self._pad_feat:
            x = F.pad(x, (0, self._pad_feat))
        b = x.shape[0]
        x = x.view(b, self.n_patches, self.patch_dim)
        return self.patch_proj(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "pixel":
            toks = self._pixel_tokens(x)
        else:
            toks = self._feature_tokens(x)
        cls = self.cls.expand(toks.shape[0], -1, -1)
        seq = torch.cat([cls, toks], dim=1)
        h = self.encoder(seq)
        return h[:, 0]


class ActorCritic(nn.Module):
    """One shared encoder; discrete actor (Categorical) and scalar state-value head."""
    def __init__(
        self,
        *,
        obs_mode: str,
        arch: str,
        num_actions: int,
        frame_stack: int = 4,
        feature_dim: int = 128,
    ):
        super().__init__()
        self.obs_mode = obs_mode
        self.arch = arch
        if obs_mode == "pixel":
            self.cnn = NatureCNN(in_channels=frame_stack)
            dim_in = self.cnn._n_flat
        else:
            self.cnn = None
            dim_in = feature_dim

        if arch == "shallow_mlp":
            if obs_mode == "pixel":
                self.backbone = ShallowMLP(dim_in, 64)
            else:
                self.backbone = ShallowMLP(feature_dim, 64)
            d = self.backbone.dim_out
        elif arch == "deep_mlp":
            if obs_mode == "pixel":
                self.backbone = DeepMLP(dim_in, 256, n_blocks=3)
            else:
                self.backbone = DeepMLP(feature_dim, 256, n_blocks=3)
            d = self.backbone.dim_out
        elif arch == "transformer":
            if obs_mode == "pixel":
                self.backbone = LightTransformer(
                    "pixel", cnn_flat_dim=dim_in, n_patches=16, d_model=128, n_heads=4, n_layers=2
                )
            else:
                self.backbone = LightTransformer(
                    "feature",
                    cnn_flat_dim=None,
                    feature_dim=feature_dim,
                    n_patches=16,
                    d_model=128,
                    n_heads=4,
                    n_layers=2,
                )
            d = self.backbone.dim_out
        else:
            raise ValueError(arch)

        self.critic = layer_init(nn.Linear(d, 1), std=1.0)
        self.actor = layer_init(nn.Linear(d, num_actions), std=0.01)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        # uint8 obs: pixels in [0,1]; RAM bytes in [0,1] for stable MLP/Transformer inputs.
        if self.obs_mode == "pixel":
            x = self.cnn(obs / 255.0)
        else:
            x = obs.float() / 255.0
        return self.backbone(x)

    def forward(self, obs: torch.Tensor) -> tuple[Categorical, torch.Tensor]:
        h = self.encode(obs)
        logits = self.actor(h)
        probs = Categorical(logits=logits)
        value = self.critic(h).squeeze(-1)
        return probs, value

    def act(self, obs: torch.Tensor, deterministic: bool = False):
        probs, value = self.forward(obs)
        if deterministic:
            action = probs.probs.argmax(dim=-1)
        else:
            action = probs.sample()
        logp = probs.log_prob(action)
        return action, logp, probs.entropy(), value


class ActorOnly(nn.Module):
    """Policy network only; delegates encode + actor head to a nested ActorCritic (critic unused)."""

    def __init__(self, **kwargs):
        super().__init__()
        self.core = ActorCritic(**kwargs)
        self.obs_mode = self.core.obs_mode

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.core.encode(obs)

    def forward(self, obs: torch.Tensor) -> Categorical:
        h = self.encode(obs)
        logits = self.core.actor(h)
        return Categorical(logits=logits)

    def act(self, obs: torch.Tensor, deterministic: bool = False):
        dist = self.forward(obs)
        if deterministic:
            action = dist.probs.argmax(dim=-1)
        else:
            action = dist.sample()
        logp = dist.log_prob(action)
        return action, logp, dist.entropy()
