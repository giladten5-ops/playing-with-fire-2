"""PyTorch mirror of the C++17 AZNetInfer policy+value architecture and .azbin exporter."""

from __future__ import annotations

import os
import struct
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F

IN_CH = 19
BOARD_H = 13
BOARD_W = 15
C1 = 20
C2 = 28
C3 = 28
SCALARS_DIM = 20
FC_DIM = 96
NUM_ACTIONS = 6
FEAT_DIM = C1 * 9 + C3 + C3 + SCALARS_DIM  # 256


class AZNet(nn.Module):
    """Compact Policy+Value ResNet-style encoder mirrored 1:1 in C++ AZNetInfer."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(IN_CH, C1, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(C1, C2, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(C2, C3, kernel_size=3, stride=1, padding=1)
        self.fc1 = nn.Linear(FEAT_DIM, FC_DIM)
        self.pi_head = nn.Linear(FC_DIM, NUM_ACTIONS)
        self.v_head = nn.Linear(FC_DIM, 1)

    def forward(
        self,
        obs: th.Tensor,
        scalars: th.Tensor,
        px: th.Tensor,
        py: th.Tensor,
    ) -> Tuple[th.Tensor, th.Tensor]:
        batch_size = obs.shape[0]
        h1 = F.relu(self.conv1(obs))  # (B, 20, 13, 15)
        h2 = F.relu(self.conv2(h1))   # (B, 28, 7, 8)
        h3 = F.relu(self.conv3(h2))   # (B, 28, 7, 8)

        # Pad h1 by 1 on each spatial side so valid center (px, py) maps to (px + 1, py + 1)
        h1_pad = F.pad(h1, (1, 1, 1, 1), mode="constant", value=0.0)
        px_l = px.long()
        py_l = py.long()
        valid = (px_l >= 0) & (px_l < BOARD_W) & (py_l >= 0) & (py_l < BOARD_H)
        px_safe = th.where(valid, px_l, th.zeros_like(px_l))
        py_safe = th.where(valid, py_l, th.zeros_like(py_l))

        # Vectorized 3x3 slice around (py_safe + 1, px_safe + 1)
        dy = th.arange(3, device=obs.device, dtype=th.long).view(1, 3, 1)
        dx = th.arange(3, device=obs.device, dtype=th.long).view(1, 1, 3)
        ys = py_safe.view(batch_size, 1, 1) + dy
        xs = px_safe.view(batch_size, 1, 1) + dx
        b_idx = th.arange(batch_size, device=obs.device, dtype=th.long).view(batch_size, 1, 1)
        # Transpose so patch matches C++ order: (B, C1, 3, 3) -> reshape(B, C1 * 9)
        patch = h1_pad[b_idx, :, ys, xs].permute(0, 3, 1, 2).reshape(batch_size, C1 * 9)
        patch = patch * valid.to(patch.dtype).view(batch_size, 1)

        avg_pool = h3.mean(dim=(2, 3))
        max_pool = h3.amax(dim=(2, 3))
        feat = th.cat([patch, avg_pool, max_pool, scalars], dim=1)
        hidden = F.relu(self.fc1(feat))
        logits = self.pi_head(hidden)
        value = th.tanh(self.v_head(hidden)).squeeze(-1)
        return logits, value


def export_azbin(model: AZNet, path: str) -> None:
    """Serializes AZNet weights into binary .azbin format for C++ AZNetInfer."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp_path = path + ".tmp"
    sd = model.state_dict()
    tensors = [
        sd["conv1.weight"], sd["conv1.bias"],
        sd["conv2.weight"], sd["conv2.bias"],
        sd["conv3.weight"], sd["conv3.bias"],
        sd["fc1.weight"], sd["fc1.bias"],
        sd["pi_head.weight"], sd["pi_head.bias"],
        sd["v_head.weight"], sd["v_head.bias"],
    ]
    with open(tmp_path, "wb") as f:
        f.write(b"AZB1")
        f.write(struct.pack("<I", 1))
        f.write(struct.pack("<9i", IN_CH, BOARD_H, BOARD_W, C1, C2, C3, SCALARS_DIM, FC_DIM, NUM_ACTIONS))
        for t in tensors:
            arr = np.ascontiguousarray(t.detach().cpu().numpy(), dtype=np.float32)
            f.write(arr.tobytes(order="C"))
    os.replace(tmp_path, path)


def save_az_checkpoint(
    model: AZNet,
    pt_path: str,
    azbin_path: str,
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    os.makedirs(os.path.dirname(pt_path) or ".", exist_ok=True)
    th.save({"state_dict": model.state_dict(), "meta": meta or {}}, pt_path)
    export_azbin(model, azbin_path)


def load_az_checkpoint(pt_path: str, device: str = "cpu") -> Tuple[AZNet, Dict[str, Any]]:
    payload = th.load(pt_path, map_location=device, weights_only=False)
    model = AZNet().to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, dict(payload.get("meta", {}))


def _swap_cols(pi: th.Tensor, a: int, b: int) -> th.Tensor:
    out = pi.clone()
    out[:, a] = pi[:, b]
    out[:, b] = pi[:, a]
    return out


def augment_batch_4x(
    obs: th.Tensor,
    scalars: th.Tensor,
    px: th.Tensor,
    py: th.Tensor,
    pi: th.Tensor,
    z: th.Tensor,
) -> Tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor, th.Tensor, th.Tensor]:
    """Applies the 4 exact board flip/rotation symmetries preserving Bomb/Action equivalence."""
    obs_h = th.flip(obs, dims=[-1])
    px_h = th.where(px >= 0, (BOARD_W - 1) - px, px)
    pi_h = _swap_cols(pi, 3, 4)  # LEFT <-> RIGHT

    obs_v = th.flip(obs, dims=[-2])
    py_v = th.where(py >= 0, (BOARD_H - 1) - py, py)
    pi_v = _swap_cols(pi, 1, 2)  # UP <-> DOWN

    obs_hv = th.flip(obs, dims=[-2, -1])
    pi_hv = _swap_cols(pi_h, 1, 2)

    return (
        th.cat([obs, obs_h, obs_v, obs_hv], dim=0),
        th.cat([scalars, scalars, scalars, scalars], dim=0),
        th.cat([px, px_h, px, px_h], dim=0),
        th.cat([py, py, py_v, py_v], dim=0),
        th.cat([pi, pi_h, pi_v, pi_hv], dim=0),
        th.cat([z, z, z, z], dim=0),
    )
