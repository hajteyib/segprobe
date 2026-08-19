from __future__ import annotations

import hashlib
import random
from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import ArrayLike

from segprobe.geometry import Geometry

Box = tuple[int, int, int, int]
Padding = int | tuple[int, int]
CropBounds = tuple[int, int, int, int, int, int]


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
    params: Mapping[str, object] = field(default_factory=dict, hash=False)
    spacing_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0)

    def __post_init__(self) -> None:
        if not isinstance(self.strategy, str) or not self.strategy:
            raise ValueError("strategy must be a non-empty string.")
        if not isinstance(self.oracle_z_range, bool):
            raise TypeError("oracle_z_range must be a boolean.")
        if not isinstance(self.params, Mapping):
            raise TypeError("params must be a mapping.")
        geometry = Geometry(self.shape_zyx, self.spacing_zyx)
        object.__setattr__(self, "shape_zyx", geometry.shape_zyx)
        object.__setattr__(self, "spacing_zyx", geometry.spacing_zyx)
        object.__setattr__(self, "params", deepcopy(dict(self.params)))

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

    @property
    def geometry(self) -> Geometry:
        return Geometry(self.shape_zyx, self.spacing_zyx)

    def to_prior_channel(
        self,
        *,
        manual_only: bool = False,
        dtype: object = np.float32,
        value: int | float = 1,
    ) -> np.ndarray:
        """Rasterize the delivered boxes as a ``z, y, x`` model input channel."""

        if not isinstance(manual_only, bool):
            raise TypeError("manual_only must be a boolean.")
        prior = np.zeros(self.shape_zyx, dtype=dtype)
        for prompt in self.prompts:
            if manual_only and not prompt.is_manual:
                continue
            x_min, y_min, x_max, y_max = prompt.box
            prior[prompt.z, y_min:y_max, x_min:x_max] = value
        return prior

    def to_crop_bounds(
        self,
        *,
        margin: int | tuple[int, int, int] = 0,
        margin_mm: float | None = None,
    ) -> CropBounds:
        """Return a half-open ``zyxzyx`` crop enclosing every delivered box."""

        if not self.prompts:
            raise ValueError("Cannot create crop bounds from a plan without prompts.")
        margin_zyx = _margin_zyx(margin)
        if margin_mm is not None:
            if margin_zyx != (0, 0, 0):
                raise ValueError("Use margin or margin_mm, not both.")
            margin_zyx = self.geometry.margin_zyx(margin_mm)
        margin_z, margin_y, margin_x = margin_zyx
        depth, height, width = self.shape_zyx
        z_min = max(0, min(prompt.z for prompt in self.prompts) - margin_z)
        y_min = max(0, min(prompt.box[1] for prompt in self.prompts) - margin_y)
        x_min = max(0, min(prompt.box[0] for prompt in self.prompts) - margin_x)
        z_max = min(depth, max(prompt.z for prompt in self.prompts) + 1 + margin_z)
        y_max = min(height, max(prompt.box[3] for prompt in self.prompts) + margin_y)
        x_max = min(width, max(prompt.box[2] for prompt in self.prompts) + margin_x)
        return z_min, y_min, x_min, z_max, y_max, x_max

    def to_dict(self) -> dict[str, object]:
        return {
            "strategy": self.strategy,
            "shape_zyx": list(self.shape_zyx),
            "spacing_zyx": list(self.spacing_zyx),
            "oracle_z_range": self.oracle_z_range,
            "params": deepcopy(dict(self.params)),
            "manual_boxes": self.manual_boxes,
            "generated_boxes": self.generated_boxes,
            "prompts": [
                {"z": prompt.z, "box_xyxy": list(prompt.box), "is_manual": prompt.is_manual}
                for prompt in self.prompts
            ],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> PromptPlan:
        """Restore a prompt plan previously produced by :meth:`to_dict`."""

        if not isinstance(payload, Mapping):
            raise TypeError("Prompt plan payload must be a mapping.")
        try:
            strategy = payload["strategy"]
            shape_zyx = _shape_zyx(payload["shape_zyx"])
            prompt_payloads = payload["prompts"]
        except KeyError as error:
            raise ValueError(f"Prompt plan payload is missing {error.args[0]!r}.") from error

        if not isinstance(strategy, str) or not strategy:
            raise ValueError("strategy must be a non-empty string.")
        if not isinstance(prompt_payloads, Sequence) or isinstance(prompt_payloads, str):
            raise TypeError("prompts must be a sequence.")

        prompts = []
        for item in prompt_payloads:
            if not isinstance(item, Mapping):
                raise TypeError("Each prompt must be a mapping.")
            try:
                z = _integer(item["z"], name="prompt z")
                box = _box(item["box_xyxy"])
                is_manual = item["is_manual"]
            except KeyError as error:
                raise ValueError(f"Prompt payload is missing {error.args[0]!r}.") from error
            if not isinstance(is_manual, bool):
                raise TypeError("is_manual must be a boolean.")
            prompts.append(BoxPrompt(z=z, box=box, is_manual=is_manual))

        oracle_z_range = payload.get("oracle_z_range", True)
        params = payload.get("params", {})
        plan = cls(
            strategy=strategy,
            shape_zyx=shape_zyx,
            prompts=tuple(prompts),
            oracle_z_range=oracle_z_range,
            params=params,
            spacing_zyx=payload.get("spacing_zyx", (1.0, 1.0, 1.0)),
        )
        for key, actual in (
            ("manual_boxes", plan.manual_boxes),
            ("generated_boxes", plan.generated_boxes),
        ):
            if key in payload and payload[key] != actual:
                raise ValueError(f"{key} does not match the serialized prompts.")
        return plan


def tight_box(mask_slice: ArrayLike, *, padding: Padding = 0) -> Box:
    """Return a half-open ``xyxy`` box around one non-empty 2D mask."""

    mask = np.asarray(mask_slice) > 0
    if mask.ndim != 2:
        raise ValueError(f"Expected a 2D mask, got shape {mask.shape}.")
    if not mask.any():
        raise ValueError("Cannot create a box from an empty mask.")
    padding_y, padding_x = _padding_yx(padding)
    ys, xs = np.where(mask)
    return _clamp_box(
        (
            int(xs.min()) - padding_x,
            int(ys.min()) - padding_y,
            int(xs.max()) + 1 + padding_x,
            int(ys.max()) + 1 + padding_y,
        ),
        height=mask.shape[0],
        width=mask.shape[1],
    )


def slice_boxes(
    mask: ArrayLike,
    *,
    padding: Padding = 0,
    geometry: Geometry | None = None,
    padding_mm: float | None = None,
) -> PromptPlan:
    """Create one manual box on every positive slice of a 3D mask."""

    target = _non_empty_3d_mask(mask)
    _require_geometry_for_mm(geometry, padding_mm)
    geometry = _geometry_for(target, geometry)
    pixel_padding, params = _resolve_padding(padding, geometry, padding_mm)
    prompts = tuple(
        BoxPrompt(z=z, box=tight_box(target[z], padding=pixel_padding))
        for z in _positive_slices(target)
    )
    return PromptPlan(
        "slice_boxes",
        target.shape,
        prompts,
        params=params,
        spacing_zyx=geometry.spacing_zyx,
    )


def global_box(
    mask: ArrayLike,
    *,
    padding: Padding = 0,
    geometry: Geometry | None = None,
    padding_mm: float | None = None,
) -> PromptPlan:
    """Reuse one manually drawn global XY box on every positive slice."""

    target = _non_empty_3d_mask(mask)
    _require_geometry_for_mm(geometry, padding_mm)
    geometry = _geometry_for(target, geometry)
    pixel_padding, params = _resolve_padding(padding, geometry, padding_mm)
    positive = _positive_slices(target)
    box = tight_box(target.any(axis=0), padding=pixel_padding)
    prompts = tuple(
        BoxPrompt(z=z, box=box, is_manual=(index == 0)) for index, z in enumerate(positive)
    )
    return PromptPlan(
        "global_box",
        target.shape,
        prompts,
        params=params,
        spacing_zyx=geometry.spacing_zyx,
    )


def sparse_boxes(
    mask: ArrayLike,
    *,
    every: int,
    padding: Padding = 0,
    geometry: Geometry | None = None,
    padding_mm: float | None = None,
) -> PromptPlan:
    """Draw boxes every N positive slices and linearly interpolate the rest."""

    target = _non_empty_3d_mask(mask)
    _require_geometry_for_mm(geometry, padding_mm)
    geometry = _geometry_for(target, geometry)
    pixel_padding, padding_params = _resolve_padding(padding, geometry, padding_mm)
    every = _positive_int(every, name="every")
    prompts = []
    for component in _contiguous_runs(_positive_slices(target)):
        anchors = _anchor_slices(component, every)
        anchor_boxes = {z: tight_box(target[z], padding=pixel_padding) for z in anchors}
        prompts.extend(
            BoxPrompt(
                z=z,
                box=(
                    anchor_boxes[z]
                    if z in anchor_boxes
                    else _interpolate_box(z, anchors, anchor_boxes, target.shape)
                ),
                is_manual=z in anchor_boxes,
            )
            for z in component
        )
    return PromptPlan(
        f"sparse_boxes_every_{every}",
        target.shape,
        tuple(prompts),
        params={"every": every, **padding_params, "separate_z_components": True},
        spacing_zyx=geometry.spacing_zyx,
    )


def interpolate_boxes(
    anchors: Mapping[int, Sequence[int]],
    *,
    shape_zyx: tuple[int, int, int],
    slices: Iterable[int] | None = None,
    spacing_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> PromptPlan:
    """Linearly interpolate user-provided boxes without requiring a reference mask."""

    shape = _shape_zyx(shape_zyx)
    if not isinstance(anchors, Mapping) or len(anchors) < 2:
        raise ValueError("anchors must contain at least two boxes.")

    anchor_boxes: dict[int, Box] = {}
    for raw_z, raw_box in anchors.items():
        z = _integer(raw_z, name="anchor z")
        if not 0 <= z < shape[0]:
            raise ValueError(f"Anchor z index {z} is outside depth {shape[0]}.")
        if z in anchor_boxes:
            raise ValueError(f"Duplicate anchor z index {z}.")
        anchor_boxes[z] = _box(raw_box)

    anchor_slices = sorted(anchor_boxes)
    if slices is None:
        requested_slices = list(range(anchor_slices[0], anchor_slices[-1] + 1))
    else:
        requested_slices = [_integer(z, name="slice z") for z in slices]
        if requested_slices != sorted(requested_slices) or len(requested_slices) != len(
            set(requested_slices)
        ):
            raise ValueError("slices must contain unique, increasing z indices.")
        if not requested_slices:
            raise ValueError("slices cannot be empty.")

    if not set(anchor_slices).issubset(requested_slices):
        raise ValueError("slices must include every anchor z index.")
    if requested_slices[0] < anchor_slices[0] or requested_slices[-1] > anchor_slices[-1]:
        raise ValueError("slices must stay between the first and last anchors.")

    prompts = tuple(
        BoxPrompt(
            z=z,
            box=(
                anchor_boxes[z]
                if z in anchor_boxes
                else _interpolate_box(z, anchor_slices, anchor_boxes, shape)
            ),
            is_manual=z in anchor_boxes,
        )
        for z in requested_slices
    )
    return PromptPlan(
        "interpolate_boxes",
        shape,
        prompts,
        oracle_z_range=False,
        params={"interpolation": "linear", "slices": requested_slices},
        spacing_zyx=spacing_zyx,
    )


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
    seed = _integer(seed, name="seed")
    rng = random.Random(seed)
    left, right, top, bottom = (rng.randint(0, max_expand) for _ in range(4))
    box_width = original[2] - original[0]
    box_height = original[3] - original[1]
    dx = rng.randint(
        max(-max_translate, -box_width - right + 1),
        min(max_translate, box_width + left - 1),
    )
    dy = rng.randint(
        max(-max_translate, -box_height - bottom + 1),
        min(max_translate, box_height + top - 1),
    )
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
    if not _boxes_intersect(original, candidate):
        raise RuntimeError("Internal error: jittered box does not overlap the source box.")
    return candidate


def jitter_plan(
    plan: PromptPlan,
    *,
    max_translate: int = 0,
    max_expand: int = 0,
    seed: int,
    sample_key: str,
) -> PromptPlan:
    """Perturb all delivered boxes without changing the recorded manual effort."""

    if not isinstance(sample_key, str) or not sample_key:
        raise ValueError("sample_key must be a non-empty string.")
    seed = _integer(seed, name="seed")
    max_translate = _non_negative_int(max_translate, name="max_translate")
    max_expand = _non_negative_int(max_expand, name="max_expand")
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
    params = deepcopy(dict(plan.params))
    transforms = list(params.get("transforms", []))
    transforms.append(
        {
            "name": "jitter",
            "max_translate": max_translate,
            "max_expand": max_expand,
            "seed": seed,
            "sample_key": sample_key,
            "preserve_overlap": True,
        }
    )
    params["transforms"] = transforms
    return replace(plan, strategy=f"{plan.strategy}+jitter", prompts=prompts, params=params)


def _non_empty_3d_mask(mask: ArrayLike) -> np.ndarray:
    target = np.asarray(mask) > 0
    if target.ndim != 3:
        raise ValueError(f"Expected a 3D mask in z,y,x order, got shape {target.shape}.")
    if not target.any():
        raise ValueError("Cannot create oracle prompts from an empty mask.")
    return target


def _geometry_for(target: np.ndarray, geometry: Geometry | None) -> Geometry:
    if geometry is None:
        return Geometry(target.shape)
    if not isinstance(geometry, Geometry):
        raise TypeError("geometry must be a Geometry instance.")
    if geometry.shape_zyx != target.shape:
        raise ValueError(
            f"Geometry shape {geometry.shape_zyx} does not match mask shape {target.shape}."
        )
    return geometry


def _require_geometry_for_mm(geometry: Geometry | None, padding_mm: float | None) -> None:
    if padding_mm is not None and geometry is None:
        raise ValueError("geometry is required when padding_mm is used.")


def _resolve_padding(
    padding: Padding,
    geometry: Geometry,
    padding_mm: float | None,
) -> tuple[tuple[int, int], dict[str, object]]:
    padding_yx = _padding_yx(padding)
    if padding_mm is None:
        stored: int | list[int]
        stored = padding_yx[0] if padding_yx[0] == padding_yx[1] else list(padding_yx)
        return padding_yx, {"padding": stored}
    if padding_yx != (0, 0):
        raise ValueError("Use padding or padding_mm, not both.")
    converted = geometry.padding_yx(padding_mm)
    return converted, {
        "padding_mm": float(padding_mm),
        "padding_yx": list(converted),
    }


def _positive_slices(mask: np.ndarray) -> list[int]:
    return np.flatnonzero(mask.any(axis=(1, 2))).tolist()


def _contiguous_runs(values: list[int]) -> list[list[int]]:
    runs = [[values[0]]]
    for value in values[1:]:
        if value == runs[-1][-1] + 1:
            runs[-1].append(value)
        else:
            runs.append([value])
    return runs


def _anchor_slices(slices: list[int], every: int) -> list[int]:
    anchors = slices[::every]
    if anchors[-1] != slices[-1]:
        anchors.append(slices[-1])
    return anchors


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
    x_min, y_min, x_max, y_max = (round(value) for value in box)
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


def _shape_zyx(value: object) -> tuple[int, int, int]:
    if not isinstance(value, Sequence) or isinstance(value, str) or len(value) != 3:
        raise ValueError(f"shape_zyx must contain three integers, got {value!r}.")
    shape = tuple(_integer(item, name="shape value") for item in value)
    if min(shape) <= 0:
        raise ValueError(f"shape_zyx must be positive, got {shape}.")
    return shape


def _box(value: object) -> Box:
    if not isinstance(value, Sequence) or isinstance(value, str) or len(value) != 4:
        raise ValueError(f"box must contain four integers, got {value!r}.")
    return tuple(_integer(item, name="box coordinate") for item in value)


def _integer(value: object, *, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, got {value!r}.")
    return value


def _non_negative_int(value: int, *, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}.")
    return value


def _padding_yx(value: Padding) -> tuple[int, int]:
    if isinstance(value, tuple) and len(value) == 2:
        return (
            _non_negative_int(value[0], name="padding y"),
            _non_negative_int(value[1], name="padding x"),
        )
    return (_non_negative_int(value, name="padding"),) * 2


def _margin_zyx(value: int | tuple[int, int, int]) -> tuple[int, int, int]:
    if isinstance(value, tuple) and len(value) == 3:
        return tuple(_non_negative_int(item, name="margin value") for item in value)
    return (_non_negative_int(value, name="margin"),) * 3


def _positive_int(value: int, *, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return value
