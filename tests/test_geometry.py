from __future__ import annotations

import json

import numpy as np
import pytest

from segprobe import Geometry, PromptPlan, slice_boxes, sparse_boxes, tight_box


def test_geometry_converts_physical_padding_conservatively() -> None:
    geometry = Geometry((4, 20, 30), spacing_zyx=(2.5, 0.8, 0.5))

    assert geometry.padding_yx(3.0) == (4, 6)
    assert geometry.voxel_volume_mm3 == pytest.approx(1.0)
    assert geometry.to_dict() == {
        "shape_zyx": [4, 20, 30],
        "spacing_zyx": [2.5, 0.8, 0.5],
    }


def test_prompt_padding_can_be_declared_in_millimetres() -> None:
    mask = np.zeros((2, 20, 30), dtype=np.uint8)
    mask[0, 10:12, 10:12] = 1
    geometry = Geometry(mask.shape, spacing_zyx=(3.0, 2.0, 0.5))

    plan = slice_boxes(mask, geometry=geometry, padding_mm=3.0)

    assert plan.prompts[0].box == (4, 8, 18, 14)
    assert plan.spacing_zyx == (3.0, 2.0, 0.5)
    assert plan.params == {"padding_mm": 3.0, "padding_yx": [2, 6]}


def test_pixel_padding_accepts_separate_y_and_x_values() -> None:
    mask = np.zeros((10, 12), dtype=np.uint8)
    mask[4:6, 5:7] = 1

    assert tight_box(mask, padding=(2, 3)) == (2, 2, 10, 8)


def test_physical_padding_rejects_ambiguous_or_mismatched_geometry() -> None:
    mask = np.ones((2, 3, 4), dtype=np.uint8)

    with pytest.raises(ValueError, match="not both"):
        slice_boxes(mask, padding=1, geometry=Geometry(mask.shape), padding_mm=2)
    with pytest.raises(ValueError, match="does not match"):
        slice_boxes(mask, geometry=Geometry((3, 3, 4)), padding_mm=2)
    with pytest.raises(ValueError, match="geometry is required"):
        slice_boxes(mask, padding_mm=2)


def test_plan_rasterizes_all_or_only_manual_boxes() -> None:
    mask = np.zeros((5, 8, 8), dtype=np.uint8)
    mask[:, 2:4, 3:5] = 1
    plan = sparse_boxes(mask, every=4)

    full = plan.to_prior_channel()
    manual = plan.to_prior_channel(manual_only=True, dtype=np.uint8)

    assert full.shape == mask.shape
    assert full.dtype == np.float32
    assert np.flatnonzero(full.any(axis=(1, 2))).tolist() == [0, 1, 2, 3, 4]
    assert np.flatnonzero(manual.any(axis=(1, 2))).tolist() == [0, 4]


def test_plan_creates_physical_crop_bounds() -> None:
    mask = np.zeros((8, 20, 30), dtype=np.uint8)
    mask[2:5, 8:12, 10:15] = 1
    plan = slice_boxes(mask, geometry=Geometry(mask.shape, (2.0, 1.0, 0.5)))

    assert plan.to_crop_bounds() == (2, 8, 10, 5, 12, 15)
    assert plan.to_crop_bounds(margin_mm=2.0) == (1, 6, 6, 6, 14, 19)


def test_geometry_survives_json_round_trip_and_old_payloads_still_load() -> None:
    mask = np.ones((2, 3, 4), dtype=np.uint8)
    plan = slice_boxes(mask, geometry=Geometry(mask.shape, (2.0, 0.7, 0.7)))
    restored = PromptPlan.from_dict(json.loads(json.dumps(plan.to_dict())))
    legacy = plan.to_dict()
    legacy.pop("spacing_zyx")

    assert restored == plan
    assert PromptPlan.from_dict(legacy).spacing_zyx == (1.0, 1.0, 1.0)
