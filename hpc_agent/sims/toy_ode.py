"""Toy 'physics' residual used as a stand-in for FEM/CFD codes in mock mode.

Minimize (k - target)^2 + noise; target defaults to golden-ratio-ish 1.618.
Represents an external solver the agent does not reimplement — only calls.
"""
from __future__ import annotations

import math
import random
from typing import Any


def _splitmix64_noise(seed_int: int) -> float:
    mask = (1 << 64) - 1
    x = (seed_int + 0x9E3779B97F4A7C15) & mask
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
    x ^= x >> 31
    return -0.01 + 0.02 * ((x >> 11) * (1.0 / (1 << 53)))


def run_toy_ode(parameters: dict[str, Any], seed: int = 0, *, noise_kind: str = "legacy") -> dict[str, float]:
    k = float(parameters.get("k", 1.0))
    target = float(parameters.get("target", (1 + math.sqrt(5)) / 2))
    if noise_kind == "legacy":
        rng = random.Random(seed ^ hash(round(k, 6)) & 0xFFFFFFFF)
        noise = rng.uniform(-0.01, 0.01)
    elif noise_kind == "splitmix64":
        noise = _splitmix64_noise(seed ^ (int(round(k * 1_000_000)) & 0xFFFFFFFF))
    else:
        raise ValueError(f"unknown mock noise: {noise_kind}")
    residual = (k - target) ** 2 + abs(noise)
    return {
        "k": k,
        "target": target,
        "residual": residual,
        "fitness": -residual,
    }
