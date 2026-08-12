from __future__ import annotations

import json

import numpy as np
import pytest

from segprobe import (
    BoxPrompt,
    PromptPlan,
    global_box,
    interpolate_boxes,
    jitter_box,
    jitter_plan,
    slice_boxes,
    sparse_boxes,
    tight_box,
)


def test_tight_box_is_half_open_and_clamped() -> None:
    mask = np.zeros((6, 7), dtype=np.uint8)
    mask[1:3, 0:2] = 1

    assert tight_box(mask) == (0, 1, 2, 3)
    assert tight_box(mask, padding=2) == (0, 0, 4, 5)


@pytest.mark.parametrize(
    ("mask", "message"),
    [
        (np.zeros((2, 3, 4)), "2D mask"),
        (np.zeros((3, 4)), "empty mask"),
    ],
)
def test_tight_box_rejects_invalid_masks(mask: np.ndarray, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        tight_box(mask)


def test_slice_boxes_use_only_positive_slices() -> None:
    mask = np.zeros((5, 8, 9), dtype=np.uint8)
    mask[1, 2:4, 3:5] = 1
    mask[3, 5:7, 0:2] = 1

    plan = slice_boxes(mask, padding=1)

    assert [prompt.z for prompt in plan.prompts] == [1, 3]
    assert [prompt.box for prompt in plan.prompts] == [(2, 1, 6, 5), (0, 4, 3, 8)]
    assert plan.manual_boxes == 2
    assert plan.generated_boxes == 0
    assert plan.manual_fraction == 1.0


def test_global_box_is_drawn_once_and_reused() -> None:
    mask = np.zeros((5, 8, 9), dtype=np.uint8)
    mask[1, 2:4, 3:5] = 1
    mask[3, 5:7, 1:2] = 1

    plan = global_box(mask, padding=1)

    assert [prompt.box for prompt in plan.prompts] == [(0, 1, 6, 8), (0, 1, 6, 8)]
    assert [prompt.is_manual for prompt in plan.prompts] == [True, False]
    assert plan.manual_boxes == 1
    assert plan.generated_boxes == 1


def test_sparse_boxes_interpolate_and_include_last_slice() -> None:
    mask = np.zeros((7, 12, 12), dtype=np.uint8)
    for z in range(1, 6):
        mask[z, 2 + z : 4 + z, 1 + z : 3 + z] = 1

    plan = sparse_boxes(mask, every=3)

    assert [prompt.z for prompt in plan.prompts] == [1, 2, 3, 4, 5]
    assert [prompt.z for prompt in plan.prompts if prompt.is_manual] == [1, 4, 5]
    assert [prompt.box for prompt in plan.prompts] == [
        (2, 3, 4, 5),
        (3, 4, 5, 6),
        (4, 5, 6, 7),
        (5, 6, 7, 8),
        (6, 7, 8, 9),
    ]
    assert plan.manual_boxes == 3
    assert plan.generated_boxes == 2


def test_sparse_every_one_matches_slice_boxes() -> None:
    mask = np.zeros((3, 5, 5), dtype=np.uint8)
    mask[:, 1:3, 2:4] = 1

    sparse = sparse_boxes(mask, every=1, padding=1)
    dense = slice_boxes(mask, padding=1)

    assert [prompt.box for prompt in sparse.prompts] == [prompt.box for prompt in dense.prompts]
    assert sparse.manual_boxes == dense.manual_boxes


def test_sparse_boxes_keep_disconnected_z_components_separate() -> None:
    mask = np.zeros((8, 20, 20), dtype=np.uint8)
    mask[1, 2:4, 2:4] = 1
    mask[2, 3:5, 3:5] = 1
    mask[6, 14:16, 14:16] = 1
    mask[7, 15:17, 15:17] = 1

    plan = sparse_boxes(mask, every=3)

    assert [prompt.z for prompt in plan.prompts] == [1, 2, 6, 7]
    assert [prompt.z for prompt in plan.prompts if prompt.is_manual] == [1, 2, 6, 7]
    assert plan.params["separate_z_components"] is True


def test_interpolate_boxes_works_without_a_reference_mask() -> None:
    plan = interpolate_boxes(
        {2: (2, 4, 6, 8), 6: (6, 8, 10, 12)},
        shape_zyx=(10, 20, 20),
    )

    assert [prompt.z for prompt in plan.prompts] == [2, 3, 4, 5, 6]
    assert [prompt.box for prompt in plan.prompts] == [
        (2, 4, 6, 8),
        (3, 5, 7, 9),
        (4, 6, 8, 10),
        (5, 7, 9, 11),
        (6, 8, 10, 12),
    ]
    assert plan.manual_boxes == 2
    assert plan.generated_boxes == 3
    assert plan.oracle_z_range is False


def test_interpolate_boxes_accepts_selected_slices_and_rejects_extrapolation() -> None:
    anchors = {2: (2, 2, 4, 4), 6: (6, 6, 8, 8)}

    plan = interpolate_boxes(anchors, shape_zyx=(8, 10, 10), slices=[2, 4, 6])

    assert [prompt.z for prompt in plan.prompts] == [2, 4, 6]
    with pytest.raises(ValueError, match="between the first and last"):
        interpolate_boxes(anchors, shape_zyx=(8, 10, 10), slices=[1, 2, 4, 6])
    with pytest.raises(ValueError, match="include every anchor"):
        interpolate_boxes(anchors, shape_zyx=(8, 10, 10), slices=[2, 3, 4])


@pytest.mark.parametrize("factory", [slice_boxes, global_box])
def test_prompt_plans_reject_empty_masks(factory) -> None:
    with pytest.raises(ValueError, match="empty mask"):
        factory(np.zeros((2, 3, 4), dtype=np.uint8))


@pytest.mark.parametrize("value", [-1, 1.5, True])
def test_invalid_padding_is_rejected(value) -> None:
    mask = np.ones((2, 2), dtype=np.uint8)
    with pytest.raises(ValueError, match="padding"):
        tight_box(mask, padding=value)


@pytest.mark.parametrize("value", [0, -1, 1.5, True])
def test_invalid_sparse_spacing_is_rejected(value) -> None:
    mask = np.ones((2, 3, 4), dtype=np.uint8)
    with pytest.raises(ValueError, match="every"):
        sparse_boxes(mask, every=value)


def test_jitter_box_is_deterministic_and_valid() -> None:
    box = (3, 4, 8, 10)

    first = jitter_box(
        box,
        shape_yx=(12, 11),
        max_translate=4,
        max_expand=5,
        seed=42,
    )
    second = jitter_box(
        box,
        shape_yx=(12, 11),
        max_translate=4,
        max_expand=5,
        seed=42,
    )

    assert first == second
    assert 0 <= first[0] < first[2] <= 11
    assert 0 <= first[1] < first[3] <= 12
    assert first[0] < box[2] and box[0] < first[2]
    assert first[1] < box[3] and box[1] < first[3]


def test_jitter_box_preserves_overlap_without_silent_fallbacks() -> None:
    box = (250, 250, 252, 252)
    jittered = {
        jitter_box(
            box,
            shape_yx=(512, 512),
            max_translate=200,
            max_expand=0,
            seed=seed,
        )
        for seed in range(50)
    }

    assert len(jittered) > 1
    assert all(
        candidate[0] < box[2]
        and box[0] < candidate[2]
        and candidate[1] < box[3]
        and box[1] < candidate[3]
        for candidate in jittered
    )


def test_jitter_plan_preserves_effort_and_uses_sample_key() -> None:
    mask = np.zeros((4, 12, 12), dtype=np.uint8)
    mask[1:4, 3:7, 4:8] = 1
    plan = sparse_boxes(mask, every=2)

    first = jitter_plan(plan, max_translate=2, max_expand=3, seed=7, sample_key="case-a")
    repeated = jitter_plan(plan, max_translate=2, max_expand=3, seed=7, sample_key="case-a")
    other = jitter_plan(plan, max_translate=2, max_expand=3, seed=7, sample_key="case-b")

    assert first == repeated
    assert first.prompts != other.prompts
    assert first.manual_boxes == plan.manual_boxes
    assert first.generated_boxes == plan.generated_boxes
    assert first.strategy.endswith("+jitter")
    assert first.params["transforms"] == [
        {
            "name": "jitter",
            "max_translate": 2,
            "max_expand": 3,
            "seed": 7,
            "sample_key": "case-a",
            "preserve_overlap": True,
        }
    ]


def test_jitter_plan_requires_a_non_empty_sample_key() -> None:
    plan = slice_boxes(np.ones((2, 4, 4), dtype=np.uint8))

    with pytest.raises(TypeError, match="sample_key"):
        jitter_plan(plan, seed=1)
    with pytest.raises(ValueError, match="non-empty"):
        jitter_plan(plan, seed=1, sample_key="")


def test_prompt_plan_validates_order_and_bounds() -> None:
    with pytest.raises(ValueError, match="unique, increasing"):
        PromptPlan(
            "bad",
            (2, 4, 4),
            (BoxPrompt(1, (0, 0, 2, 2)), BoxPrompt(0, (0, 0, 2, 2))),
        )
    with pytest.raises(ValueError, match="Invalid box"):
        PromptPlan("bad", (2, 4, 4), (BoxPrompt(0, (-1, 0, 2, 2)),))


def test_plan_dict_contains_effort_and_plain_values() -> None:
    mask = np.zeros((2, 4, 4), dtype=np.uint8)
    mask[:, 1:3, 1:3] = 1

    payload = global_box(mask).to_dict()

    assert payload["shape_zyx"] == [2, 4, 4]
    assert payload["manual_boxes"] == 1
    assert payload["generated_boxes"] == 1
    assert payload["prompts"][0]["box_xyxy"] == [1, 1, 3, 3]
    assert payload["params"] == {"padding": 0}


def test_prompt_plan_json_round_trip() -> None:
    plan = interpolate_boxes(
        {1: (1, 2, 4, 5), 3: (3, 4, 6, 7)},
        shape_zyx=(5, 10, 10),
    )

    restored = PromptPlan.from_dict(json.loads(json.dumps(plan.to_dict())))

    assert restored == plan


def test_prompt_plan_from_dict_rejects_inconsistent_effort() -> None:
    payload = global_box(np.ones((2, 4, 4), dtype=np.uint8)).to_dict()
    payload["manual_boxes"] = 99

    with pytest.raises(ValueError, match="manual_boxes"):
        PromptPlan.from_dict(payload)
