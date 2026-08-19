"""A resumable cohort example using small synthetic volumes."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from segprobe import (
    Case,
    Model,
    PromptProtocol,
    prompt_effort_curves,
    run_study,
    slice_boxes,
    sparse_boxes,
    write_protocol_lock,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("segprobe_demo"))
    return parser.parse_args()


def make_cases() -> list[Case]:
    cases = []
    for index, depth in enumerate((5, 8, 11)):
        target = np.zeros((depth, 32, 32), dtype=np.uint8)
        target[:, 10:20, 12:22] = 1
        cases.append(Case(f"demo-{index + 1:02d}", target.astype(np.float32), target))
    return cases


def predictor(volume: np.ndarray, z_index: int, box_xyxy) -> np.ndarray:
    x_min, y_min, x_max, y_max = box_xyxy
    result = np.zeros(volume.shape[1:3], dtype=bool)
    result[y_min:y_max, x_min:x_max] = volume[z_index, y_min:y_max, x_min:x_max] > 0.5
    return result


def main() -> None:
    args = parse_args()
    protocols = [
        PromptProtocol(
            "sparse-4",
            lambda case: sparse_boxes(case.target, every=4, padding=2),
            params={"every": 4, "padding": 2},
        ),
        PromptProtocol(
            "dense",
            lambda case: slice_boxes(case.target, padding=2),
            params={"padding": 2},
        ),
    ]
    models = [Model("threshold-demo", predictor, params={"threshold": 0.5})]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_protocol_lock(
        args.output_dir / "protocol.lock.json",
        protocols=protocols,
        models=models,
        evaluation={"metrics": ["dice", "iou"]},
    )
    results = run_study(
        make_cases(),
        protocols,
        models,
        output_path=args.output_dir / "results.json",
    )

    for curve in prompt_effort_curves(results):
        print(curve.model)
        for point in curve.points:
            print(
                f"  {point.protocol}: boxes={point.mean_manual_boxes:.1f}, "
                f"dice={point.mean_score:.3f}"
            )


if __name__ == "__main__":
    main()
