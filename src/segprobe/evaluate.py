from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from functools import wraps
from numbers import Real
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from segprobe.prompts import Box, PromptPlan


class SlicePredictor(Protocol):
    """Minimal interface needed to evaluate a slice-based model."""

    def __call__(self, image: np.ndarray, z_index: int, box_xyxy: Box) -> ArrayLike: ...


class VolumePredictor(Protocol):
    """Minimal interface needed to evaluate a model that consumes a full volume."""

    def __call__(self, image: np.ndarray, plan: PromptPlan) -> ArrayLike: ...


@dataclass(frozen=True, slots=True)
class PostprocessStep:
    """A named mask transformation whose parameters are saved with each result."""

    name: str
    function: Callable[[np.ndarray], ArrayLike] = field(repr=False, compare=False)
    params: Mapping[str, object] = field(default_factory=dict, hash=False)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("Postprocess step name must be a non-empty string.")
        if not callable(self.function):
            raise TypeError("Postprocess step function must be callable.")
        if not isinstance(self.params, Mapping):
            raise TypeError("Postprocess step params must be a mapping.")
        params = deepcopy(dict(self.params))
        try:
            json.dumps(params, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "Postprocess step params must contain JSON-compatible finite values."
            ) from error
        object.__setattr__(self, "params", params)

    def to_dict(self) -> dict[str, object]:
        return {"name": self.name, "params": deepcopy(dict(self.params))}


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    prediction: NDArray[np.bool_]
    dice: float
    iou: float
    target_voxels: int
    prediction_voxels: int
    manual_boxes: int
    generated_boxes: int
    prompted_slices: int
    raw_dice: float
    raw_iou: float
    threshold: float
    postprocessing: tuple[Mapping[str, object], ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        """Return scalar and protocol fields, ready for JSON or CSV output."""

        return {
            "dice": self.dice,
            "iou": self.iou,
            "raw_dice": self.raw_dice,
            "raw_iou": self.raw_iou,
            "target_voxels": self.target_voxels,
            "prediction_voxels": self.prediction_voxels,
            "manual_boxes": self.manual_boxes,
            "generated_boxes": self.generated_boxes,
            "prompted_slices": self.prompted_slices,
            "threshold": self.threshold,
            "postprocessing": [deepcopy(dict(item)) for item in self.postprocessing],
        }


def evaluate(
    predictor: SlicePredictor,
    image: ArrayLike,
    target: ArrayLike,
    plan: PromptPlan,
    *,
    threshold: float = 0.0,
    postprocess: Sequence[PostprocessStep] = (),
) -> EvaluationResult:
    """Evaluate a slice predictor and report mask quality and prompt effort."""

    image_array, target_array = _inputs(image, target, plan)
    threshold = _threshold(threshold)
    raw_prediction = np.zeros(plan.shape_zyx, dtype=bool)
    expected_slice_shape = plan.shape_zyx[1:]
    for prompt in plan.prompts:
        output = np.asarray(predictor(image_array, prompt.z, prompt.box))
        if output.shape != expected_slice_shape:
            raise ValueError(
                f"Predictor returned shape {output.shape} on z={prompt.z}; "
                f"expected {expected_slice_shape}."
            )
        raw_prediction[prompt.z] = output > threshold

    return _result(raw_prediction, target_array, plan, threshold, postprocess)


def evaluate_volume(
    predictor: VolumePredictor,
    image: ArrayLike,
    target: ArrayLike,
    plan: PromptPlan,
    *,
    threshold: float = 0.0,
    postprocess: Sequence[PostprocessStep] = (),
) -> EvaluationResult:
    """Evaluate a predictor that receives the full image and prompt plan once."""

    image_array, target_array = _inputs(image, target, plan)
    threshold = _threshold(threshold)
    output = np.asarray(predictor(image_array, plan))
    if output.shape != plan.shape_zyx:
        raise ValueError(
            f"Volume predictor returned shape {output.shape}; expected {plan.shape_zyx}."
        )
    return _result(output > threshold, target_array, plan, threshold, postprocess)


def lift_slice_predictor(predictor: SlicePredictor) -> VolumePredictor:
    """Adapt a slice predictor to the volume-predictor interface."""

    if not callable(predictor):
        raise TypeError("predictor must be callable.")

    @wraps(predictor)
    def lifted(image: np.ndarray, plan: PromptPlan) -> np.ndarray:
        prediction: np.ndarray | None = None
        expected_shape = plan.shape_zyx[1:]
        for prompt in plan.prompts:
            output = np.asarray(predictor(image, prompt.z, prompt.box))
            if output.shape != expected_shape:
                raise ValueError(
                    f"Predictor returned shape {output.shape} on z={prompt.z}; "
                    f"expected {expected_shape}."
                )
            if prediction is None:
                prediction = np.zeros(plan.shape_zyx, dtype=output.dtype)
            prediction[prompt.z] = output
        if prediction is None:
            prediction = np.zeros(plan.shape_zyx, dtype=bool)
        return prediction

    return lifted


def largest_connected_component(mask: ArrayLike) -> NDArray[np.bool_]:
    """Keep the largest face-connected component of a 2D or 3D binary mask."""

    binary = np.asarray(mask) > 0
    if binary.ndim not in (2, 3):
        raise ValueError(f"Expected a 2D or 3D mask, got shape {binary.shape}.")
    if not binary.any():
        return binary

    visited = np.zeros(binary.shape, dtype=bool)
    best: list[tuple[int, ...]] = []
    for start_array in np.argwhere(binary):
        start = tuple(int(value) for value in start_array)
        if visited[start]:
            continue
        visited[start] = True
        stack = [start]
        component: list[tuple[int, ...]] = []
        while stack:
            index = stack.pop()
            component.append(index)
            for neighbour in _face_neighbours(index, binary.shape):
                if binary[neighbour] and not visited[neighbour]:
                    visited[neighbour] = True
                    stack.append(neighbour)
        if len(component) > len(best):
            best = component

    result = np.zeros(binary.shape, dtype=bool)
    for index in best:
        result[index] = True
    return result


def dice(prediction: ArrayLike, target: ArrayLike) -> float:
    """Compute binary Dice, using 1.0 when both masks are empty."""

    prediction_array, target_array = _same_shape_binary_masks(prediction, target)
    denominator = int(prediction_array.sum()) + int(target_array.sum())
    if denominator == 0:
        return 1.0
    intersection = int(np.logical_and(prediction_array, target_array).sum())
    return 2.0 * intersection / denominator


def iou(prediction: ArrayLike, target: ArrayLike) -> float:
    """Compute binary intersection over union, using 1.0 when both masks are empty."""

    prediction_array, target_array = _same_shape_binary_masks(prediction, target)
    union = int(np.logical_or(prediction_array, target_array).sum())
    if union == 0:
        return 1.0
    intersection = int(np.logical_and(prediction_array, target_array).sum())
    return intersection / union


def _inputs(
    image: ArrayLike,
    target: ArrayLike,
    plan: PromptPlan,
) -> tuple[np.ndarray, NDArray[np.bool_]]:
    image_array = np.asarray(image)
    target_array = np.asarray(target) > 0
    if target_array.shape != plan.shape_zyx:
        raise ValueError(
            f"Target shape {target_array.shape} does not match plan shape {plan.shape_zyx}."
        )
    if image_array.ndim < 3 or image_array.shape[:3] != plan.shape_zyx:
        raise ValueError(
            f"Image must start with plan shape {plan.shape_zyx}, got {image_array.shape}."
        )
    return image_array, target_array


def _result(
    raw_prediction: NDArray[np.bool_],
    target: NDArray[np.bool_],
    plan: PromptPlan,
    threshold: float,
    postprocess: Sequence[PostprocessStep],
) -> EvaluationResult:
    raw_dice = dice(raw_prediction, target)
    raw_iou = iou(raw_prediction, target)
    prediction = raw_prediction.copy()
    specs = []
    for step in postprocess:
        if not isinstance(step, PostprocessStep):
            raise TypeError("postprocess must contain PostprocessStep instances.")
        transformed = np.asarray(step.function(prediction)) > 0
        if transformed.shape != plan.shape_zyx:
            raise ValueError(
                f"Postprocess step {step.name!r} returned shape {transformed.shape}; "
                f"expected {plan.shape_zyx}."
            )
        prediction = transformed
        specs.append(step.to_dict())
    return EvaluationResult(
        prediction=prediction,
        dice=dice(prediction, target),
        iou=iou(prediction, target),
        raw_dice=raw_dice,
        raw_iou=raw_iou,
        target_voxels=int(target.sum()),
        prediction_voxels=int(prediction.sum()),
        manual_boxes=plan.manual_boxes,
        generated_boxes=plan.generated_boxes,
        prompted_slices=len(plan.prompts),
        threshold=threshold,
        postprocessing=tuple(specs),
    )


def _threshold(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("threshold must be a number.")
    value = float(value)
    if not np.isfinite(value):
        raise ValueError("threshold must be finite.")
    return value


def _face_neighbours(index: tuple[int, ...], shape: tuple[int, ...]) -> list[tuple[int, ...]]:
    neighbours = []
    for axis in range(len(shape)):
        for step in (-1, 1):
            candidate = list(index)
            candidate[axis] += step
            if 0 <= candidate[axis] < shape[axis]:
                neighbours.append(tuple(candidate))
    return neighbours


def _same_shape_binary_masks(
    prediction: ArrayLike, target: ArrayLike
) -> tuple[np.ndarray, np.ndarray]:
    prediction_array = np.asarray(prediction) > 0
    target_array = np.asarray(target) > 0
    if prediction_array.shape != target_array.shape:
        raise ValueError(
            f"Prediction and target shapes differ: {prediction_array.shape} vs {target_array.shape}."
        )
    return prediction_array, target_array
