"""The small network behind `wayfinder.positions`. Imported only when a reader is made: it needs PyTorch.

One half turns the minimap into a feature for every 2 x 2 pixels, plus "nothing", "attacker" or
"defender". The other half turns a portrait into the same kind of feature. An agent is found where the
two agree, so an agent added later needs a portrait and no training.
"""
from __future__ import annotations

import io
from typing import Sequence

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional

PORTRAIT = 24


def _layer(inputs: int, outputs: int, step: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, step, 1, bias=False), nn.BatchNorm2d(outputs), nn.ReLU(inplace=True)
    )


class IconNet(nn.Module):
    def __init__(self, size: int = 64) -> None:
        super().__init__()
        self.at_full = nn.Sequential(_layer(3, 24), _layer(24, 32))
        self.at_half = nn.Sequential(_layer(32, 64, 2), _layer(64, 64), _layer(64, 64))
        self.at_quarter = nn.Sequential(_layer(64, 96, 2), _layer(96, 96), _layer(96, 96))
        self.at_eighth = nn.Sequential(_layer(96, 128, 2), _layer(128, 128))
        self.up_quarter, self.up_half = _layer(224, 96), _layer(160, 96)
        self.side, self.feature = nn.Conv2d(96, 3, 1), nn.Conv2d(96, size, 1)
        self.portrait = nn.Sequential(
            _layer(4, 32), _layer(32, 48), _layer(48, 64, 2), _layer(64, 96), _layer(96, 96, 2),
            nn.Conv2d(96, 96, 6), nn.ReLU(), nn.Flatten(), nn.Linear(96, size),
        )
        self.sharpness = nn.Parameter(torch.tensor(2.5))

    def look(self, pictures: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        half = self.at_half(self.at_full(pictures))
        quarter = self.at_quarter(half)
        up = functional.interpolate(self.at_eighth(quarter), size=quarter.shape[2:], mode="bilinear")
        up = self.up_quarter(torch.cat([quarter, up], 1))
        up = self.up_half(torch.cat([half, functional.interpolate(up, size=half.shape[2:], mode="bilinear")], 1))
        return self.side(up), functional.normalize(self.feature(up), dim=1)

    def know(self, portraits: torch.Tensor) -> torch.Tensor:
        return functional.normalize(self.portrait(portraits), dim=1)


def portrait_input(portrait: np.ndarray) -> np.ndarray:
    """A round BGRA portrait as the network sees it: small, over grey, with its own shape as a fourth layer."""
    small = cv2.resize(portrait, (PORTRAIT, PORTRAIT), interpolation=cv2.INTER_AREA).astype(np.float32)
    alpha = small[..., 3:] / 255
    colour = (small[..., :3] * alpha + 117 * (1 - alpha)) / 255
    return np.concatenate([colour, alpha], 2).transpose(2, 0, 1).astype(np.float32)


class Matcher:
    def __init__(self, weights: bytes, portraits: Sequence[np.ndarray], device: str = "cpu") -> None:
        self.device = device
        self.net = IconNet()
        self.net.load_state_dict(torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True))
        self.net.eval().to(device)
        with torch.inference_mode():
            self.known = self.net.know(torch.from_numpy(np.stack([portrait_input(p) for p in portraits])).to(device))

    def __call__(self, view: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Chances of nothing, attacker and defender, and likeness to every portrait, per 2 x 2 pixels."""
        return self.many([view])[0]

    def many(self, views: Sequence[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]]:
        """The same for views of one size, looked at together."""
        pictures = torch.from_numpy(np.stack(views).transpose(0, 3, 1, 2)).to(self.device).float() / 255
        height, width = pictures.shape[2:]
        pictures = functional.pad(pictures, (0, -width % 8, 0, -height % 8))
        with torch.inference_mode():
            side, feature = self.net.look(pictures)
            likeness = torch.einsum("behw,ae->bahw", feature, self.known) * self.net.sharpness.exp()
            return list(zip(torch.softmax(side, 1).cpu().numpy(), likeness.cpu().numpy()))
