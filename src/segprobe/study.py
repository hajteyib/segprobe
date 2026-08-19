from __future__ import annotations

import hashlib
import json
import os
import statistics
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from segprobe._version import __version__
from segprobe.evaluate import (
    EvaluationResult,
    PostprocessStep,
    SlicePredictor,
    VolumePredictor,
    evaluate,
    evaluate_volume,
)
from segprobe.prompts import PromptPlan


@dataclass(frozen=True, slots=True)
class Case:
    """One in-memory image/target pair identified by a stable, non-secret key."""

    case_id: str
    image: ArrayLike = field(repr=False, compare=False)
    target: ArrayLike = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.case_id, str) or not self.case_id:
            raise ValueError("case_id must be a non-empty string.")
        image = np.asarray(self.image)
        target = np.asarray(self.target)
        if target.ndim != 3:
            raise ValueError(f"Case target must be 3D, got shape {target.shape}.")
        if image.ndim < 3 or image.shape[:3] != target.shape:
            raise ValueError(
                f"Case image must start with target shape {target.shape}, got {image.shape}."
            )
        object.__setattr__(self, "image", image)
        object.__setattr__(self, "target", target)


@dataclass(frozen=True, slots=True)
class PromptProtocol:
    """A named prompt-plan builder and the parameters declared for its lockfile."""

    name: str
    builder: Callable[[Case], PromptPlan] = field(repr=False, compare=False)
    params: Mapping[str, object] = field(default_factory=dict, hash=False)

    def __post_init__(self) -> None:
        _named_callable(self.name, self.builder, "Prompt protocol")
        object.__setattr__(self, "params", _plain_mapping(self.params, "protocol params"))

    def to_dict(self) -> dict[str, object]:
        return {"name": self.name, "params": deepcopy(dict(self.params))}


@dataclass(frozen=True, slots=True)
class Model:
    """A named slice or volume predictor and its declared reproducibility metadata."""

    name: str
    predictor: SlicePredictor | VolumePredictor | None = field(
        default=None, repr=False, compare=False
    )
    kind: Literal["slice", "volume"] = "slice"
    params: Mapping[str, object] = field(default_factory=dict, hash=False)
    factory: Callable[[Case], SlicePredictor | VolumePredictor] | None = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("Model name must be a non-empty string.")
        if (self.predictor is None) == (self.factory is None):
            raise ValueError("Model needs exactly one of predictor or factory.")
        selected = self.predictor if self.predictor is not None else self.factory
        if not callable(selected):
            raise TypeError("Model predictor or factory must be callable.")
        if self.kind not in ("slice", "volume"):
            raise ValueError("Model kind must be 'slice' or 'volume'.")
        object.__setattr__(self, "params", _plain_mapping(self.params, "model params"))

    def predictor_for(self, case: Case) -> SlicePredictor | VolumePredictor:
        predictor = self.factory(case) if self.factory is not None else self.predictor
        if not callable(predictor):
            raise TypeError(f"Model factory {self.name!r} did not return a callable.")
        return predictor

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "kind": self.kind,
            "per_case_factory": self.factory is not None,
            "params": deepcopy(dict(self.params)),
        }


@dataclass(frozen=True, slots=True)
class StudyResult:
    case_id: str
    model: str
    protocol: str
    strategy: str
    oracle_z_range: bool
    dice: float
    iou: float
    raw_dice: float
    raw_iou: float
    target_voxels: int
    prediction_voxels: int
    manual_boxes: int
    generated_boxes: int
    prompted_slices: int

    @classmethod
    def from_evaluation(
        cls,
        case_id: str,
        model: str,
        protocol: str,
        plan: PromptPlan,
        result: EvaluationResult,
    ) -> StudyResult:
        return cls(
            case_id=case_id,
            model=model,
            protocol=protocol,
            strategy=plan.strategy,
            oracle_z_range=plan.oracle_z_range,
            dice=result.dice,
            iou=result.iou,
            raw_dice=result.raw_dice,
            raw_iou=result.raw_iou,
            target_voxels=result.target_voxels,
            prediction_voxels=result.prediction_voxels,
            manual_boxes=result.manual_boxes,
            generated_boxes=result.generated_boxes,
            prompted_slices=result.prompted_slices,
        )

    def to_dict(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> StudyResult:
        if not isinstance(payload, Mapping):
            raise TypeError("Stored result must be a mapping.")
        try:
            return cls(**{name: payload[name] for name in cls.__dataclass_fields__})
        except KeyError as error:
            raise ValueError(f"Stored result is missing {error.args[0]!r}.") from error


@dataclass(frozen=True, slots=True)
class PromptEffortPoint:
    protocol: str
    mean_manual_boxes: float
    mean_generated_boxes: float
    mean_score: float
    score_sd: float
    cases: int


@dataclass(frozen=True, slots=True)
class PromptEffortCurve:
    model: str
    metric: Literal["dice", "iou"]
    points: tuple[PromptEffortPoint, ...]

    def normalized_area(self) -> float:
        """Area under the mean score curve after normalizing effort to ``[0, 1]``."""

        if len(self.points) < 2:
            raise ValueError("At least two effort points are needed to compute an area.")
        first = self.points[0].mean_manual_boxes
        last = self.points[-1].mean_manual_boxes
        if last == first:
            raise ValueError("Effort points must span at least two manual-box budgets.")
        area = 0.0
        for left, right in zip(self.points, self.points[1:]):
            width = (right.mean_manual_boxes - left.mean_manual_boxes) / (last - first)
            area += width * (left.mean_score + right.mean_score) / 2
        return area

    def budget_at(self, score: float) -> float | None:
        """Return the first mean manual-box budget reaching a cohort mean score."""

        for point in self.points:
            if point.mean_score >= score:
                return point.mean_manual_boxes
        return None


def run_study(
    cases: Sequence[Case],
    protocols: Sequence[PromptProtocol],
    models: Sequence[Model],
    *,
    output_path: str | Path | None = None,
    resume: bool = True,
    threshold: float = 0.0,
    postprocess: Sequence[PostprocessStep] = (),
    study_params: Mapping[str, object] | None = None,
) -> tuple[StudyResult, ...]:
    """Evaluate every case/protocol/model combination, saving after each result."""

    cases = tuple(cases)
    protocols = tuple(protocols)
    models = tuple(models)
    _unique_non_empty([case.case_id for case in cases], "case ids")
    _unique_non_empty([protocol.name for protocol in protocols], "protocol names")
    _unique_non_empty([model.name for model in models], "model names")
    if not isinstance(resume, bool):
        raise TypeError("resume must be a boolean.")

    manifest = _study_manifest(
        cases,
        protocols,
        models,
        threshold,
        postprocess,
        {} if study_params is None else study_params,
    )
    path = Path(output_path) if output_path is not None else None
    results: list[StudyResult] = []
    if path is not None and path.exists() and resume:
        stored = _read_json(path)
        if stored.get("study_sha256") != manifest["study_sha256"]:
            raise ValueError("Saved results belong to a different study definition.")
        raw_results = stored.get("results")
        if not isinstance(raw_results, list):
            raise ValueError("Saved study results must be a list.")
        results = [StudyResult.from_dict(item) for item in raw_results]

    completed = {(item.case_id, item.protocol, item.model) for item in results}
    for case in cases:
        pending_names = {
            model.name
            for model in models
            if any(
                (case.case_id, protocol.name, model.name) not in completed for protocol in protocols
            )
        }
        predictors = {
            model.name: model.predictor_for(case) for model in models if model.name in pending_names
        }
        for protocol in protocols:
            pending_models = [
                model
                for model in models
                if (case.case_id, protocol.name, model.name) not in completed
            ]
            if not pending_models:
                continue
            plan = protocol.builder(case)
            if not isinstance(plan, PromptPlan):
                raise TypeError(f"Protocol {protocol.name!r} did not return a PromptPlan.")
            for model in pending_models:
                key = (case.case_id, protocol.name, model.name)
                if model.kind == "slice":
                    evaluation = evaluate(
                        predictors[model.name],
                        case.image,
                        case.target,
                        plan,
                        threshold=threshold,
                        postprocess=postprocess,
                    )
                else:
                    evaluation = evaluate_volume(
                        predictors[model.name],
                        case.image,
                        case.target,
                        plan,
                        threshold=threshold,
                        postprocess=postprocess,
                    )
                result = StudyResult.from_evaluation(
                    case.case_id, model.name, protocol.name, plan, evaluation
                )
                results.append(result)
                completed.add(key)
                if path is not None:
                    _write_json_atomic(
                        path, {**manifest, "results": [r.to_dict() for r in results]}
                    )
    return tuple(results)


def prompt_effort_curves(
    results: Sequence[StudyResult],
    *,
    metric: Literal["dice", "iou"] = "dice",
) -> tuple[PromptEffortCurve, ...]:
    """Aggregate study results into one effort/performance curve per model."""

    if metric not in ("dice", "iou"):
        raise ValueError("metric must be 'dice' or 'iou'.")
    grouped: dict[tuple[str, str], list[StudyResult]] = defaultdict(list)
    for result in results:
        grouped[(result.model, result.protocol)].append(result)
    by_model: dict[str, list[PromptEffortPoint]] = defaultdict(list)
    for (model, protocol), rows in grouped.items():
        scores = [float(getattr(row, metric)) for row in rows]
        by_model[model].append(
            PromptEffortPoint(
                protocol=protocol,
                mean_manual_boxes=statistics.fmean(row.manual_boxes for row in rows),
                mean_generated_boxes=statistics.fmean(row.generated_boxes for row in rows),
                mean_score=statistics.fmean(scores),
                score_sd=statistics.pstdev(scores),
                cases=len(rows),
            )
        )
    return tuple(
        PromptEffortCurve(
            model=model,
            metric=metric,
            points=tuple(
                sorted(points, key=lambda point: (point.mean_manual_boxes, point.protocol))
            ),
        )
        for model, points in sorted(by_model.items())
    )


def write_protocol_lock(
    path: str | Path,
    *,
    protocols: Sequence[PromptProtocol],
    models: Sequence[Model] = (),
    evaluation: Mapping[str, object] | None = None,
    case_ids: Sequence[str] = (),
) -> str:
    """Write a deterministic JSON lockfile and return its SHA-256 digest."""

    protocols = tuple(protocols)
    models = tuple(models)
    _unique_non_empty([protocol.name for protocol in protocols], "protocol names")
    if models:
        _unique_non_empty([model.name for model in models], "model names")
    case_ids = tuple(case_ids)
    if case_ids:
        _unique_non_empty(case_ids, "case ids")
    content = {
        "schema_version": 1,
        "segprobe_version": __version__,
        "protocols": sorted(
            (protocol.to_dict() for protocol in protocols), key=lambda item: item["name"]
        ),
        "models": sorted((model.to_dict() for model in models), key=lambda item: item["name"]),
        "evaluation": _plain_mapping({} if evaluation is None else evaluation, "evaluation"),
        "case_count": len(case_ids),
        "case_ids_sha256": _digest(sorted(case_ids)) if case_ids else None,
    }
    digest = _digest(content)
    _write_json_atomic(Path(path), {**content, "sha256": digest})
    return digest


def verify_protocol_lock(path: str | Path) -> bool:
    """Check that a protocol lockfile has not changed since it was written."""

    payload = _read_json(Path(path))
    expected = payload.pop("sha256", None)
    return isinstance(expected, str) and expected == _digest(payload)


def _study_manifest(
    cases: Sequence[Case],
    protocols: Sequence[PromptProtocol],
    models: Sequence[Model],
    threshold: float,
    postprocess: Sequence[PostprocessStep],
    study_params: Mapping[str, object],
) -> dict[str, object]:
    definition = {
        "schema_version": 1,
        "segprobe_version": __version__,
        "case_count": len(cases),
        "case_ids_sha256": _digest(sorted(case.case_id for case in cases)),
        "study_params": _plain_mapping(study_params, "study params"),
        "protocols": sorted(
            (protocol.to_dict() for protocol in protocols), key=lambda item: item["name"]
        ),
        "models": sorted((model.to_dict() for model in models), key=lambda item: item["name"]),
        "evaluation": {
            "threshold": float(threshold),
            "postprocessing": [step.to_dict() for step in postprocess],
        },
    }
    return {"study": definition, "study_sha256": _digest(definition)}


def _named_callable(name: str, function: object, kind: str) -> None:
    if not isinstance(name, str) or not name:
        raise ValueError(f"{kind} name must be a non-empty string.")
    if not callable(function):
        raise TypeError(f"{kind} function must be callable.")


def _unique_non_empty(values: Sequence[str], name: str) -> None:
    if not values:
        raise ValueError(f"{name} cannot be empty.")
    if any(not isinstance(value, str) or not value for value in values):
        raise ValueError(f"{name} must contain non-empty strings.")
    if len(values) != len(set(values)):
        raise ValueError(f"{name} must be unique.")


def _plain_mapping(value: Mapping[str, object], name: str) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping.")
    result = deepcopy(dict(value))
    try:
        json.dumps(result, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must contain JSON-compatible finite values.") from error
    return result


def _digest(value: object) -> str:
    try:
        canonical = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise ValueError("Study metadata must contain JSON-compatible finite values.") from error
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _read_json(path: Path) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read JSON from {path}.") from error
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return payload


def _write_json_atomic(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)
