from __future__ import annotations

import json

import numpy as np
import pytest

from segprobe import (
    Case,
    Model,
    PromptProtocol,
    prompt_effort_curves,
    run_study,
    slice_boxes,
    sparse_boxes,
    verify_protocol_lock,
    write_protocol_lock,
)


def _cases() -> tuple[Case, ...]:
    cases = []
    for index, depth in enumerate((3, 5)):
        target = np.zeros((depth, 8, 8), dtype=np.uint8)
        target[:, 2:5, 3:6] = 1
        cases.append(Case(f"case-{index}", target.astype(np.float32), target))
    return tuple(cases)


def _slice_predictor(image, z_index, box):
    del box
    return image[z_index]


def _volume_predictor(image, plan):
    return image * plan.to_prior_channel()


def test_run_study_saves_each_combination_and_resumes(tmp_path) -> None:
    calls = []
    factory_calls = []

    def factory(case):
        factory_calls.append(case.case_id)

        def counted_volume(image, plan):
            calls.append(plan.strategy)
            return image

        return counted_volume

    protocols = (
        PromptProtocol("global", lambda case: sparse_boxes(case.target, every=99), {"every": 99}),
        PromptProtocol("dense", lambda case: slice_boxes(case.target), {"every": 1}),
    )
    models = (
        Model("slice", _slice_predictor),
        Model(
            "volume",
            kind="volume",
            params={"checkpoint": "demo"},
            factory=factory,
        ),
    )
    output = tmp_path / "study.json"

    first = run_study(_cases(), protocols, models, output_path=output)
    resumed = run_study(_cases(), protocols, models, output_path=output)

    assert len(first) == 8
    assert resumed == first
    assert len(calls) == 4
    assert factory_calls == ["case-0", "case-1"]
    assert all(result.dice == 1.0 for result in first)
    saved = json.loads(output.read_text())
    assert saved["study"]["case_count"] == 2
    assert len(saved["study"]["case_ids_sha256"]) == 64
    assert "case-0" not in json.dumps(saved["study"])


def test_resume_refuses_a_changed_protocol_definition(tmp_path) -> None:
    output = tmp_path / "study.json"
    model = Model("slice", _slice_predictor)
    first = PromptProtocol("sparse", lambda case: sparse_boxes(case.target, every=2), {"every": 2})
    changed = PromptProtocol(
        "sparse", lambda case: sparse_boxes(case.target, every=3), {"every": 3}
    )

    run_study(_cases(), [first], [model], output_path=output)

    with pytest.raises(ValueError, match="different study"):
        run_study(_cases(), [changed], [model], output_path=output)


def test_effort_curves_aggregate_protocols_and_compute_area() -> None:
    protocols = (
        PromptProtocol("sparse", lambda case: sparse_boxes(case.target, every=99)),
        PromptProtocol("dense", lambda case: slice_boxes(case.target)),
    )
    results = run_study(_cases(), protocols, [Model("slice", _slice_predictor)])

    curve = prompt_effort_curves(results)[0]

    assert curve.model == "slice"
    assert [point.protocol for point in curve.points] == ["sparse", "dense"]
    assert curve.points[0].mean_manual_boxes == 2.0
    assert curve.points[1].mean_manual_boxes == 4.0
    assert curve.normalized_area() == 1.0
    assert curve.budget_at(0.99) == 2.0
    assert curve.budget_at(1.01) is None


def test_protocol_lock_detects_manual_changes(tmp_path) -> None:
    path = tmp_path / "segprobe.lock.json"
    protocol = PromptProtocol("dense", lambda case: slice_boxes(case.target), {"padding": 0})
    model = Model("model", _slice_predictor, params={"weights": "sha256:abc"})

    digest = write_protocol_lock(
        path,
        protocols=[protocol],
        models=[model],
        evaluation={"metric": "dice", "threshold": 0.0},
        case_ids=["case-a", "case-b"],
    )

    assert len(digest) == 64
    assert verify_protocol_lock(path)
    payload = json.loads(path.read_text())
    assert payload["case_count"] == 2
    assert "case-a" not in json.dumps(payload)
    payload["evaluation"]["threshold"] = 0.5
    path.write_text(json.dumps(payload))
    assert not verify_protocol_lock(path)
