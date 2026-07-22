from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike

Box = tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class BoxPrompt:
    """One ``(x_min, y_min, x_max, y_max)`` box on a volume slice."""

    z: int
    box: Box
    is_manual: bool = True


@dataclass(frozen=True, slots=True)
class PromptPlan:
    """Boxes delivered to a model and their manual annotation cost."""

    strategy: str
    shape_zyx: tuple[int, int, int]
    prompts: tuple[BoxPrompt, ...]
    oracle_z_range: bool = True

    def __post_init__(self) -> None:
        depth, height, width = self.shape_zyx
        if min(depth, height, width) <= 0:
            raise ValueError(f"shape_zyx must be positive, got {self.shape_zyx}.")
        slices = [prompt.z for prompt in self.prompts]
        if slices != sorted(slices) or len(slices) != len(set(slices)):
            raise ValueError("Prompts must have unique, increasing z indices.")
        for prompt in self.prompts:
            if not 0 <= prompt.z < depth:
                raise ValueError(f"Prompt z index {prompt.z} is outside depth {depth}.")
            if _clamp_box(prompt.box, height=height, width=width) != prompt.box:
                raise ValueError(f"Invalid box {prompt.box} for image shape {(height, width)}.")

    @property
    def manual_boxes(self) -> int:
        return sum(prompt.is_manual for prompt in self.prompts)

    @property
    def generated_boxes(self) -> int:
        return len(self.prompts) - self.manual_boxes

    @property
    def manual_fraction(self) -> float:
        return self.manual_boxes / len(self.prompts) if self.prompts else 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "strategy": self.strategy,
            "shape_zyx": list(self.shape_zyx),
            "oracle_z_range": self.oracle_z_range,
            "manual_boxes": self.manual_boxes,
            "generated_boxes": self.generated_boxes,
            "prompts": [
                {"z": prompt.z, "box_xyxy": list(prompt.box), "is_manual": prompt.is_manual}
                for prompt in self.prompts
            ],
        }


def tight_box(mask_slice: ArrayLike, *, padding: int = 0) -> Box:
    """Return a half-open ``xyxy`` box around one non-empty 2D mask."""

    mask = np.asarray(mask_slice) > 0
    if mask.ndim != 2:
        raise ValueError(f"Expected a 2D mask, got shape {mask.shape}.")
    if not mask.any():
        raise ValueError("Cannot create a box from an empty mask.")
    padding = _non_negative_int(padding, name="padding")
    ys, xs = np.where(mask)
    return _clamp_box(
        (
            int(xs.min()) - padding,
            int(ys.min()) - padding,
            int(xs.max()) + 1 + padding,
            int(ys.max()) + 1 + padding,
        ),
        height=mask.shape[0],
        width=mask.shape[1],
    )


def slice_boxes(mask: ArrayLike, *, padding: int = 0) -> PromptPlan:
    """Create one manual box on every positive slice of a 3D mask."""

    target = _non_empty_3d_mask(mask)
    prompts = tuple(
        BoxPrompt(z=z, box=tight_box(target[z], padding=padding))
        for z in _positive_slices(target)
    )
    return PromptPlan("slice_boxes", target.shape, prompts)


def global_box(mask: ArrayLike, *, padding: int = 0) -> PromptPlan:
    """Reuse one manually drawn global XY box on every positive slice."""

    target = _non_empty_3d_mask(mask)
    positive = _positive_slices(target)
    box = tight_box(target.any(axis=0), padding=padding)
    prompts = tuple(
        BoxPrompt(z=z, box=box, is_manual=(index == 0))
        for index, z in enumerate(positive)
    )
    return PromptPlan("global_box", target.shape, prompts)


def sparse_boxes(mask: ArrayLike, *, every: int, padding: int = 0) -> PromptPlan:
    """Draw boxes every N positive slices and linearly interpolate the rest."""

    target = _non_empty_3d_mask(mask)
    every = _positive_int(every, name="every")
    positive = _positive_slices(target)
    anchors = positive[::every]
    if anchors[-1] != positive[-1]:
        anchors.append(positive[-1])
    anchor_boxes = {z: tight_box(target[z], padding=padding) for z in anchors}
    prompts = tuple(
        BoxPrompt(
            z=z,
            box=anchor_boxes.get(z) or _interpolate_box(z, anchors, anchor_boxes, target.shape),
            is_manual=z in anchor_boxes,
        )
        for z in positive
    )
    return PromptPlan(f"sparse_boxes_every_{every}", target.shape, prompts)


def jitter_box(
    box: Box,
    *,
    shape_yx: tuple[int, int],
    max_translate: int = 0,
    max_expand: int = 0,
    seed: int,
) -> Box:
    """Apply a deterministic perturbation while preserving overlap with the input box."""

    height, width = shape_yx
    if min(height, width) <= 0:
        raise ValueError(f"shape_yx must be positive, got {shape_yx}.")
    max_translate = _non_negative_int(max_translate, name="max_translate")
    max_expand = _non_negative_int(max_expand, name="max_expand")
    original = _clamp_box(box, height=height, width=width)
    rng = random.Random(seed)
    for _ in range(20):
        left, right, top, bottom = (rng.randint(0, max_expand) for _ in range(4))
        dx = rng.randint(-max_translate, max_translate)
        dy = rng.randint(-max_translate, max_translate)
        candidate = _clamp_box(
            (
                original[0] - left + dx,
                original[1] - top + dy,
                original[2] + right + dx,
                original[3] + bottom + dy,
            ),
            height=height,
            width=width,
        )
        if _boxes_intersect(original, candidate):
            return candidate
    return original


def jitter_plan(
    plan: PromptPlan,
    *,
    max_translate: int = 0,
    max_expand: int = 0,
    seed: int,
    sample_key: str = "",
) -> PromptPlan:
    """Perturb all delivered boxes without changing the recorded manual effort."""

    shape_yx = plan.shape_zyx[1:]
    prompts = tuple(
        replace(
            prompt,
            box=jitter_box(
                prompt.box,
                shape_yx=shape_yx,
                max_translate=max_translate,
                max_expand=max_expand,
                seed=_stable_seed(seed, sample_key, prompt.z),
            ),
        )
        for prompt in plan.prompts
    )
    return replace(plan, strategy=f"{plan.strategy}+jitter", prompts=prompts)


def _non_empty_3d_mask(mask: ArrayLike) -> np.ndarray:
    target = np.asarray(mask) > 0
    if target.ndim != 3:
        raise ValueError(f"Expected a 3D mask in z,y,x order, got shape {target.shape}.")
    if not target.any():
        raise ValueError("Cannot create oracle prompts from an empty mask.")
    return target


def _positive_slices(mask: np.ndarray) -> list[int]:
    return np.flatnonzero(mask.any(axis=(1, 2))).tolist()


def _interpolate_box(
    z: int,
    anchors: list[int],
    boxes: dict[int, Box],
    shape_zyx: tuple[int, int, int],
) -> Box:
    lower = max(anchor for anchor in anchors if anchor < z)
    upper = min(anchor for anchor in anchors if anchor > z)
    fraction = (z - lower) / (upper - lower)
    box = tuple(
        boxes[lower][index] + fraction * (boxes[upper][index] - boxes[lower][index])
        for index in range(4)
    )
    return _clamp_box(box, height=shape_zyx[1], width=shape_zyx[2])


def _clamp_box(
    box: tuple[int | float, int | float, int | float, int | float],
    *,
    height: int,
    width: int,
) -> Box:
    x_min, y_min, x_max, y_max = (int(round(value)) for value in box)
    x_min = min(max(0, x_min), width - 1)
    y_min = min(max(0, y_min), height - 1)
    x_max = min(max(x_min + 1, x_max), width)
    y_max = min(max(y_min + 1, y_max), height)
    return x_min, y_min, x_max, y_max


def _boxes_intersect(first: Box, second: Box) -> bool:
    return (
        first[0] < second[2]
        and second[0] < first[2]
        and first[1] < second[3]
        and second[1] < first[3]
    )


def _stable_seed(seed: int, sample_key: str, z: int) -> int:
    digest = hashlib.sha256(f"{seed}:{sample_key}:{z}".encode()).digest()
    return int.from_bytes(digest[:8], byteorder="big")


def _non_negative_int(value: int, *, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}.")
    return value


def _positive_int(value: int, *, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return value
