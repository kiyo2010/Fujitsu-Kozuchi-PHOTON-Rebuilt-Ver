"""Golden-section heuristic for a fixed, sequential mock residual experiment."""
from __future__ import annotations

import math


class GoldenPrecisionError(ValueError):
    pass


class GoldenBracket:
    ratio = (math.sqrt(5.0) - 1.0) / 2.0

    def __init__(self, low: float, high: float):
        if not (math.isfinite(low) and math.isfinite(high) and low < high):
            raise ValueError("golden-section bounds must be finite and increasing")
        self.low = float(low)
        self.high = float(high)
        self.left: tuple[float, float] | None = None
        self.right: tuple[float, float] | None = None

    def next_k(self) -> float:
        if self.left is None:
            value = self.high - self.ratio * (self.high - self.low)
        else:
            value = self.low + self.ratio * (self.high - self.low)
        if not math.isfinite(value) or not self.low < value < self.high:
            raise GoldenPrecisionError("golden-section bracket exhausted at floating-point precision")
        if value in (self.left[0] if self.left is not None else None, self.right[0] if self.right is not None else None):
            raise GoldenPrecisionError("golden-section bracket cannot select another representable point")
        return value

    def record(self, k: float, residual: float | None) -> bool:
        if residual is None or not math.isfinite(residual) or k != self.next_k():
            return False
        if self.left is None:
            self.left = (k, residual)
        else:
            self.right = (k, residual)
        if self.left is not None and self.right is not None:
            if self.left[1] <= self.right[1]:
                self.high = self.right[0]
                self.right = self.left
                self.left = None
            else:
                self.low = self.left[0]
                self.left = self.right
                self.right = None
        return True
