"""Model-agnostic box-prompt evaluation for slice-based segmentation."""

from promptsegeval.evaluate import EvaluationResult, SlicePredictor, dice, evaluate, iou
from promptsegeval.prompts import (
    Box,
    BoxPrompt,
    PromptPlan,
    global_box,
    jitter_box,
    jitter_plan,
    slice_boxes,
    sparse_boxes,
    tight_box,
)

__all__ = [
    "Box",
    "BoxPrompt",
    "EvaluationResult",
    "PromptPlan",
    "SlicePredictor",
    "dice",
    "evaluate",
    "global_box",
    "iou",
    "jitter_box",
    "jitter_plan",
    "slice_boxes",
    "sparse_boxes",
    "tight_box",
]

__version__ = "0.1.0"
