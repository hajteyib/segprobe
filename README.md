# SegProbe

SegProbe is a focused toolkit for reproducible prompt evaluation in medical
image segmentation. It makes prompt-efficiency and prompt-robustness experiments
easy to define, compare, and reuse across models.

With one NumPy dependency, SegProbe can:

- generate dense, global, and sparse-interpolated box protocols;
- perturb boxes reproducibly;
- measure manual prompt effort alongside segmentation quality;
- evaluate any slice-based model through one Python callback.

It grew from real MedSAM evaluation code used to answer two practical
questions: how many manual boxes does a model need, and how much does its result
change when those boxes are imperfect?

## Install

The package is not published yet. Install the local version with:

```bash
python -m pip install -e .
```

## Quick example

```python
from segprobe import evaluate, sparse_boxes

plan = sparse_boxes(target_mask, every=3, padding=5)


def predictor(volume, z_index, box_xyxy):
    image_slice = volume[z_index]
    return my_model.predict(image_slice, box=box_xyxy)


result = evaluate(predictor, image_volume, target_mask, plan)

print(result.dice)
print(result.manual_boxes)
```

`predictor` is the only model-specific part. It can call MedSAM, SAM2,
nnInteractive, or a local model.

## Prompt plans

```python
from segprobe import global_box, jitter_plan, slice_boxes, sparse_boxes

dense = slice_boxes(mask, padding=5)
single = global_box(mask, padding=5)
sparse = sparse_boxes(mask, every=3, padding=5)
noisy = jitter_plan(
    dense,
    max_translate=5,
    max_expand=10,
    seed=42,
    sample_key="case-001",
)
```

| Function | Manual effort | Boxes delivered to the model |
| --- | ---: | --- |
| `slice_boxes` | one per positive slice | manual boxes |
| `global_box` | one per volume | the same XY box on each positive slice |
| `sparse_boxes` | one every N positive slices, plus the last | manual anchors and interpolated boxes |
| `jitter_plan` | unchanged | deterministically perturbed boxes |

Each plan reports `manual_boxes`, `generated_boxes`, and `manual_fraction`. It
can also be converted to plain Python values with `plan.to_dict()`.

## Coordinate convention

Masks use `z, y, x` array order. Boxes use
`(x_min, y_min, x_max, y_max)` with exclusive maximum coordinates. A box can be
used directly for NumPy slicing:

```python
crop = image[y_min:y_max, x_min:x_max]
```

All generated boxes are clamped to the image. Interpolated coordinates are
rounded to the nearest integer.

## Important limitation

The current generators create prompts from a reference mask. They are intended
for controlled oracle-prompt evaluation, not automatic localization.

Only reference-positive slices receive a box. This means the positive z-range
is still known, including with `global_box` and `sparse_boxes`. Results should
therefore be described as prompt-effort or prompt-robustness experiments, not
as end-to-end detection results.

The manual-box count is a transparent effort proxy. It is not a measurement of
annotation time.

SegProbe is a research evaluation tool. It is not intended for clinical
decision-making.

## Why keep this separate from a study repository?

A study repository contains its data preparation, model configuration, splits,
and analyses. SegProbe contains only the reusable prompt protocol. A study
can pin the exact package version it used and keep its scientific pipeline
independent.

## Related work

SegProbe provides the reusable protocol layer, rather than another segmentation
model or a repository tied to one experiment. Related benchmarking work includes
[RadioActive](https://arxiv.org/abs/2411.07885),
[BREPS](https://arxiv.org/abs/2601.15123), and
[IMIS-Bench](https://github.com/uni-medical/IMIS-Bench). The
[3DAnnotationSimSAM2](https://github.com/KatherLab/3DAnnotationSimSAM2) project
also studies annotation effort, with a workflow built specifically around SAM2.

## Development

```bash
python -m pip install -e ".[dev]"
ruff check .
pytest -q
python -m build
```

The runtime dependency is only NumPy. Tests use small synthetic masks and do
not download images or model weights.

## Citation

If SegProbe supports your research, please cite the software using the metadata
in [`CITATION.cff`](CITATION.cff).

## License

Apache-2.0.
