# SegProbe

SegProbe makes box-prompt experiments reproducible across medical image
segmentation models. It generates prompt protocols, records the manual effort,
and evaluates the resulting masks through one small API.

![SegProbe overview](docs/assets/segprobe-overview.png)

It started as code we used while testing MedSAM. We wanted to answer simple
questions without rewriting the evaluation each time:

- How many boxes must be drawn manually?
- What happens if boxes are sparse, larger, or slightly misplaced?
- Can the same protocol be compared across different models?

SegProbe has one runtime dependency: NumPy. It does not download a model or a
dataset.

## Install

The package is not on PyPI yet. For now, install it from a local clone:

```bash
python -m pip install -e .
```

## Quick start

```python
from segprobe import evaluate, sparse_boxes

plan = sparse_boxes(target_mask, every=3, padding=5)

def predictor(volume, z_index, box_xyxy):
    image_slice = volume[z_index]
    return my_model.predict(image_slice, box=box_xyxy)

result = evaluate(predictor, image_volume, target_mask, plan)

print(result.dice)
print(result.manual_boxes)
print(result.generated_boxes)
```

The `predictor` function is the only model-specific part. It can call MedSAM,
SAM2, nnInteractive, or your own slice-based model.

## Prompt protocols

```python
from segprobe import global_box, slice_boxes, sparse_boxes

dense = slice_boxes(mask, padding=5)
global_prompt = global_box(mask, padding=5)
sparse = sparse_boxes(mask, every=3, padding=5)
```

| Protocol | Manual effort | Boxes sent to the model |
| --- | ---: | --- |
| `slice_boxes` | one per positive slice | one manual box on each slice |
| `global_box` | one per volume | the same box reused on all positive slices |
| `sparse_boxes` | one every N positive slices, plus the last | manual anchors and interpolated boxes |

Each plan reports `manual_boxes`, `generated_boxes`, and `manual_fraction`.
`plan.to_dict()` returns plain Python values ready for JSON.

### Sparse prompts

Here, only five boxes are drawn manually. The other fifteen are interpolated.

![Sparse box interpolation through a CT volume](docs/assets/sparse-prompts.gif)

Blue boxes are manual anchors. Orange dashed boxes are generated between them.
The green line is the reference-mask contour.

## Prompt robustness

Box size and placement can change a promptable model's result. SegProbe can add
padding or apply deterministic perturbations, so the same stress test can be
run again with the same seed.

```python
from segprobe import jitter_plan

noisy = jitter_plan(
    dense,
    max_translate=5,
    max_expand=10,
    seed=42,
    sample_key="case-001",
)
```

![Box size, translation, and expansion](docs/assets/prompt-geometry.gif)

## Inputs and image formats

SegProbe works with arrays, not a specific medical file format. CT, MRI, PET,
and other 3D images can use the same API after they are loaded into NumPy.

- The mask must have shape `(z, y, x)`.
- The image must start with the same dimensions: `(z, y, x)` or
  `(z, y, x, channels)`.
- Boxes use `(x_min, y_min, x_max, y_max)`, with exclusive maximum coordinates.

NIfTI, DICOM, NRRD, and other files can be loaded with tools such as NiBabel,
SimpleITK, or pydicom. File loading stays outside SegProbe so the core package
remains small and does not impose an imaging stack.

## Evaluation output

`evaluate` returns the predicted 3D mask together with:

- Dice and IoU;
- target and prediction voxel counts;
- manual and generated box counts;
- number of prompted slices.

The scalar values are available with `result.to_dict()` for a CSV or JSON
report.

## Scope

The current prompt generators use a reference mask. They are made for
controlled oracle-prompt evaluation, not automatic lesion localization.

Only reference-positive slices receive a box, so the positive z-range is known.
Results should be described as prompt-effort or prompt-robustness experiments,
not end-to-end detection results.

The manual-box count is an effort proxy. It is not a measurement of annotation
time. SegProbe is a research evaluation tool and is not intended for clinical
decision-making.

## Development

```bash
python -m pip install -e ".[dev]"
ruff check .
pytest -q
python -m build
```

Tests use small synthetic masks. They do not download images, checkpoints, or
patient data.

## Citation

If SegProbe supports your work, please cite the software using
[`CITATION.cff`](CITATION.cff).

The images in this README use a cropped, windowed, and annotated case from the
public [LIDC-IDRI collection](https://www.cancerimagingarchive.net/collection/lidc-idri/):

> Armato III, S. G., McLennan, G., Bidaut, L., et al. (2015). Data From
> LIDC-IDRI. The Cancer Imaging Archive.
> [https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX](https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX)

LIDC-IDRI is available under the
[Creative Commons Attribution 3.0 license](https://creativecommons.org/licenses/by/3.0/).

## License

SegProbe is released under the [Apache-2.0 license](LICENSE).
