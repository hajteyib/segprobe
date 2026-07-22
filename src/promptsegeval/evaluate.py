from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from promptsegeval.prompts import Box, PromptPlan


class SlicePredictor(Protocol):
    """Minimal interface needed to evaluate any slice-based model."""

    def __call__(self, image: np.ndarray, z_index: int, box_xyxy: Box) -> ArrayLike: ...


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

    def to_dict(self) -> dict[str, int | float]:
        """Return the scalar fields, ready for JSON or CSV output."""

        return {
            "dice": self.dice,
            "iou": self.iou,
            "target_voxels": self.target_voxels,
            "prediction_voxels": self.prediction_voxels,
            "manual_boxes": self.manual_boxes,
            "generated_boxes": self.generated_boxes,
            "prompted_slices": self.prompted_slices,
        }


def evaluate(
    predictor: SlicePredictor,
    image: ArrayLike,
    target: ArrayLike,
    plan: PromptPlan,
) -> EvaluationResult:
    """Run a predictor on the plan's slices and measure mask quality and prompt effort."""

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

    prediction = np.zeros(plan.shape_zyx, dtype=bool)
    expected_slice_shape = plan.shape_zyx[1:]
    for prompt in plan.prompts:
        predicted_slice = np.asarray(predictor(image_array, prompt.z, prompt.box)) > 0
        if predicted_slice.shape != expected_slice_shape:
            raise ValueError(
                f"Predictor returned shape {predicted_slice.shape} on z={prompt.z}; "
                f"expected {expected_slice_shape}."
            )
        prediction[prompt.z] = predicted_slice

    return EvaluationResult(
        prediction=prediction,
        dice=dice(prediction, target_array),
        iou=iou(prediction, target_array),
        target_voxels=int(target_array.sum()),
        prediction_voxels=int(prediction.sum()),
        manual_boxes=plan.manual_boxes,
        generated_boxes=plan.generated_boxes,
        prompted_slices=len(plan.prompts),
    )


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
