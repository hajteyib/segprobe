from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral, Real


@dataclass(frozen=True, slots=True)
class Geometry:
    """Shape and voxel spacing of a volume, both in ``z, y, x`` order."""

    shape_zyx: tuple[int, int, int]
    spacing_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0)

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape_zyx", _shape(self.shape_zyx))
        object.__setattr__(self, "spacing_zyx", _spacing(self.spacing_zyx))

    @property
    def voxel_volume_mm3(self) -> float:
        """Physical volume represented by one voxel."""

        z, y, x = self.spacing_zyx
        return z * y * x

    def padding_yx(self, millimetres: float) -> tuple[int, int]:
        """Convert a physical in-plane margin to conservative pixel margins."""

        return self.margin_zyx(millimetres)[1:]

    def margin_zyx(self, millimetres: float) -> tuple[int, int, int]:
        """Convert a physical margin to conservative ``z, y, x`` voxel margins."""

        if isinstance(millimetres, bool) or not isinstance(millimetres, Real):
            raise TypeError("millimetres must be a non-negative number.")
        if not math.isfinite(millimetres) or millimetres < 0:
            raise ValueError("millimetres must be a finite, non-negative number.")
        return tuple(math.ceil(millimetres / spacing) for spacing in self.spacing_zyx)

    def to_dict(self) -> dict[str, list[int] | list[float]]:
        return {
            "shape_zyx": list(self.shape_zyx),
            "spacing_zyx": list(self.spacing_zyx),
        }


def _shape(value: object) -> tuple[int, int, int]:
    if not isinstance(value, Sequence) or isinstance(value, str) or len(value) != 3:
        raise ValueError(f"shape_zyx must contain three integers, got {value!r}.")
    shape = tuple(_positive_integer(item, "shape value") for item in value)
    return shape


def _spacing(value: object) -> tuple[float, float, float]:
    if not isinstance(value, Sequence) or isinstance(value, str) or len(value) != 3:
        raise ValueError(f"spacing_zyx must contain three numbers, got {value!r}.")
    spacing = tuple(_positive_number(item, "spacing value") for item in value)
    return spacing


def _positive_integer(value: object, name: str) -> int:
    if not isinstance(value, Integral) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return int(value)


def _positive_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a number, got {value!r}.")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}.")
    return number
