from __future__ import annotations

import numpy as np
import pytest

from segprobe import (
    PostprocessStep,
    dice,
    evaluate,
    evaluate_volume,
    iou,
    largest_connected_component,
    lift_slice_predictor,
    slice_boxes,
    sparse_boxes,
)


def box_threshold_predictor(image: np.ndarray, z_index: int, box_xyxy) -> np.ndarray:
    x_min, y_min, x_max, y_max = box_xyxy
    prediction = np.zeros(image.shape[1:3], dtype=bool)
    prediction[y_min:y_max, x_min:x_max] = image[z_index, y_min:y_max, x_min:x_max] > 0
    return prediction


def test_evaluate_runs_a_model_agnostic_predictor() -> None:
    target = np.zeros((4, 8, 9), dtype=np.uint8)
    target[1, 2:5, 3:6] = 1
    target[2, 3:6, 4:7] = 1
    image = target.astype(np.float32)
    plan = slice_boxes(target, padding=2)

    result = evaluate(box_threshold_predictor, image, target, plan)

    assert np.array_equal(result.prediction, target > 0)
    assert result.dice == 1.0
    assert result.iou == 1.0
    assert result.manual_boxes == 2
    assert result.generated_boxes == 0
    assert result.prompted_slices == 2
    assert "prediction" not in result.to_dict()


def test_evaluate_accepts_channels_after_zyx() -> None:
    target = np.zeros((2, 5, 6), dtype=np.uint8)
    target[0, 1:3, 2:4] = 1
    image = np.repeat(target[..., None], 3, axis=-1)
    plan = sparse_boxes(target, every=3)

    def predictor(volume, z_index, box):
        del box
        return volume[z_index, ..., 0]

    assert evaluate(predictor, image, target, plan).dice == 1.0


def test_evaluate_rejects_mismatched_input_shapes() -> None:
    target = np.ones((2, 3, 4), dtype=np.uint8)
    plan = slice_boxes(target)

    with pytest.raises(ValueError, match="Target shape"):
        evaluate(box_threshold_predictor, target, np.ones((1, 3, 4)), plan)
    with pytest.raises(ValueError, match="Image must start"):
        evaluate(box_threshold_predictor, np.ones((2, 3, 5)), target, plan)


def test_evaluate_rejects_wrong_predictor_shape() -> None:
    target = np.ones((2, 3, 4), dtype=np.uint8)
    plan = slice_boxes(target)

    def bad_predictor(image, z_index, box):
        del image, z_index, box
        return np.ones((3, 3))

    with pytest.raises(ValueError, match="Predictor returned shape"):
        evaluate(bad_predictor, target, target, plan)


def test_binary_metrics_cover_empty_partial_and_mismatched_masks() -> None:
    empty = np.zeros((2, 2), dtype=np.uint8)
    first = np.array([[1, 1], [0, 0]], dtype=np.uint8)
    second = np.array([[1, 0], [1, 0]], dtype=np.uint8)

    assert dice(empty, empty) == 1.0
    assert iou(empty, empty) == 1.0
    assert dice(first, second) == 0.5
    assert iou(first, second) == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="shapes differ"):
        dice(np.zeros((2, 2)), np.zeros((2, 3)))


def test_evaluate_volume_passes_the_full_prompt_plan() -> None:
    target = np.zeros((3, 8, 8), dtype=np.uint8)
    target[1:, 2:5, 3:6] = 1
    image = target.astype(np.float32)
    plan = sparse_boxes(target, every=3)

    def predictor(volume, received_plan):
        assert received_plan is plan
        return volume * received_plan.to_prior_channel()

    result = evaluate_volume(predictor, image, target, plan, threshold=0.5)

    assert np.array_equal(result.prediction, target > 0)
    assert result.dice == 1.0
    assert result.threshold == 0.5


def test_slice_predictor_can_be_lifted_without_changing_its_output() -> None:
    target = np.zeros((3, 8, 8), dtype=np.uint8)
    target[1:, 2:5, 3:6] = 1
    plan = slice_boxes(target)

    direct = evaluate(box_threshold_predictor, target, target, plan)
    lifted = evaluate_volume(lift_slice_predictor(box_threshold_predictor), target, target, plan)

    assert np.array_equal(lifted.prediction, direct.prediction)


def test_postprocessing_is_named_and_reports_raw_and_final_scores() -> None:
    target = np.zeros((3, 8, 8), dtype=np.uint8)
    target[:, 2:5, 2:5] = 1
    plan = slice_boxes(target)

    def predictor(image, received_plan):
        del received_plan
        prediction = image.copy()
        prediction[0, 7, 7] = 1
        return prediction

    step = PostprocessStep("largest_component", largest_connected_component)
    result = evaluate_volume(predictor, target, target, plan, postprocess=[step])

    assert result.raw_dice < 1.0
    assert result.dice == 1.0
    assert result.to_dict()["postprocessing"] == [{"name": "largest_component", "params": {}}]


def test_volume_and_postprocess_shapes_are_checked() -> None:
    target = np.ones((2, 3, 4), dtype=np.uint8)
    plan = slice_boxes(target)

    with pytest.raises(ValueError, match="Volume predictor returned shape"):
        evaluate_volume(lambda image, prompt: image[0], target, target, plan)

    bad_step = PostprocessStep("bad", lambda mask: mask[0])
    with pytest.raises(ValueError, match="Postprocess step 'bad'"):
        evaluate_volume(lambda image, prompt: image, target, target, plan, postprocess=[bad_step])


def test_largest_component_supports_empty_2d_and_3d_masks() -> None:
    empty = np.zeros((3, 4), dtype=np.uint8)
    mask = np.zeros((2, 5, 5), dtype=np.uint8)
    mask[:, 1:3, 1:3] = 1
    mask[1, 4, 4] = 1

    assert not largest_connected_component(empty).any()
    assert largest_connected_component(mask).sum() == 8
    with pytest.raises(ValueError, match="2D or 3D"):
        largest_connected_component(np.zeros((1, 2, 3, 4)))
