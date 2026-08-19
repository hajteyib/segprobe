"""Run SegProbe protocols with the official MedSAM ViT-B model on NIfTI crops.

The MedSAM preprocessing and decoder calls follow the official MedSAM inference
example (Apache-2.0), adapted here to the SegProbe callback API.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from segprobe import evaluate, global_box, jitter_plan, slice_boxes, sparse_boxes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark box-prompt protocols with official MedSAM on public NIfTI crops."
    )
    parser.add_argument(
        "--cases-root",
        type=Path,
        required=True,
        help="Directory containing <case_id>/image.nii.gz and mask.nii.gz.",
    )
    parser.add_argument(
        "--case-id",
        action="append",
        default=[],
        help="Case to run. Repeat for multiple cases; otherwise sorted case directories are used.",
    )
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument(
        "--one-per-patient",
        action="store_true",
        help="Keep the first sorted nodule for each LIDC patient ID.",
    )
    parser.add_argument("--medsam-repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--hu-min", type=float, default=-1000.0)
    parser.add_argument("--hu-max", type=float, default=400.0)
    return parser.parse_args()


def load_runtime(medsam_repo: Path):
    sys.path.insert(0, str(medsam_repo.resolve()))
    try:
        import nibabel as nib
        import torch
        import torch.nn.functional as torch_functional
        from segment_anything import sam_model_registry
        from skimage import transform
    except ImportError as exc:
        raise RuntimeError(
            "This example needs the official MedSAM checkout, PyTorch, NiBabel, "
            "and scikit-image. The SegProbe core still depends only on NumPy."
        ) from exc
    return nib, torch, torch_functional, transform, sam_model_registry


class MedSAMAdapter:
    """Adapt official MedSAM inference to ``predict(volume, z, box)``."""

    def __init__(
        self,
        model,
        volume: np.ndarray,
        *,
        torch_module,
        torch_functional,
        resize_transform,
        device: str,
        hu_min: float,
        hu_max: float,
    ) -> None:
        self.model = model
        self.volume = volume
        self.torch = torch_module
        self.functional = torch_functional
        self.resize_transform = resize_transform
        self.device = device
        self.hu_min = hu_min
        self.hu_max = hu_max
        self.embedding_cache: dict[int, Any] = {}

    def __call__(self, volume: np.ndarray, z_index: int, box_xyxy) -> np.ndarray:
        if volume is not self.volume:
            raise ValueError("The adapter was called with a different volume.")

        embedding = self.embedding_cache.get(z_index)
        if embedding is None:
            embedding = self._encode_slice(z_index)
            self.embedding_cache[z_index] = embedding

        height, width = volume.shape[1:]
        scaled_box = (
            np.asarray(box_xyxy, dtype=np.float32)
            / np.asarray([width, height, width, height], dtype=np.float32)
            * 1024.0
        )
        box_tensor = self.torch.as_tensor(
            scaled_box[None, None, :],
            dtype=self.torch.float32,
            device=self.device,
        )
        with self.torch.inference_mode():
            sparse_embeddings, dense_embeddings = self.model.prompt_encoder(
                points=None,
                boxes=box_tensor,
                masks=None,
            )
            low_res_logits, _ = self.model.mask_decoder(
                image_embeddings=embedding,
                image_pe=self.model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=False,
            )
            logits = self.functional.interpolate(
                low_res_logits,
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )
        return self.torch.sigmoid(logits).squeeze().cpu().numpy() > 0.5

    def _encode_slice(self, z_index: int):
        image_slice = np.clip(self.volume[z_index], self.hu_min, self.hu_max)
        scale = max(self.hu_max - self.hu_min, 1e-8)
        image_uint8 = np.uint8(np.round((image_slice - self.hu_min) / scale * 255.0))
        image_rgb = np.repeat(image_uint8[:, :, None], 3, axis=-1)
        image_1024 = self.resize_transform.resize(
            image_rgb,
            (1024, 1024),
            order=3,
            preserve_range=True,
            anti_aliasing=True,
        ).astype(np.uint8)
        image_1024 = (image_1024 - image_1024.min()) / np.clip(
            image_1024.max() - image_1024.min(),
            a_min=1e-8,
            a_max=None,
        )
        tensor = (
            self.torch.as_tensor(
                image_1024,
                dtype=self.torch.float32,
                device=self.device,
            )
            .permute(2, 0, 1)
            .unsqueeze(0)
        )
        with self.torch.inference_mode():
            return self.model.image_encoder(tensor)


def load_case(case_dir: Path, nib_module) -> tuple[np.ndarray, np.ndarray]:
    image_xyz = np.asarray(nib_module.load(case_dir / "image.nii.gz").dataobj, dtype=np.float32)
    mask_xyz = np.asarray(nib_module.load(case_dir / "mask.nii.gz").dataobj) > 0
    if image_xyz.ndim != 3 or image_xyz.shape != mask_xyz.shape:
        raise ValueError(
            f"Expected aligned 3D image and mask for {case_dir.name}, got "
            f"{image_xyz.shape} and {mask_xyz.shape}."
        )
    return image_xyz.transpose(2, 1, 0), mask_xyz.transpose(2, 1, 0)


def protocol_plans(mask: np.ndarray, *, sample_key: str):
    dense = slice_boxes(mask, padding=5)
    return [
        ("dense_p5", dense),
        ("global_p5", global_box(mask, padding=5)),
        ("sparse_2_p5", sparse_boxes(mask, every=2, padding=5)),
        ("sparse_3_p5", sparse_boxes(mask, every=3, padding=5)),
        ("sparse_5_p5", sparse_boxes(mask, every=5, padding=5)),
        ("dense_p0", slice_boxes(mask, padding=0)),
        ("dense_p10", slice_boxes(mask, padding=10)),
        (
            "dense_p5_jitter_s42",
            jitter_plan(
                dense,
                max_translate=5,
                max_expand=5,
                seed=42,
                sample_key=sample_key,
            ),
        ),
    ]


def resolve_cases(
    cases_root: Path,
    case_ids: list[str],
    limit: int,
    *,
    one_per_patient: bool,
) -> list[Path]:
    if case_ids:
        case_dirs = [cases_root / case_id for case_id in case_ids]
    else:
        case_dirs = sorted(path for path in cases_root.iterdir() if path.is_dir())
    if one_per_patient:
        filtered: list[Path] = []
        seen_patients: set[str] = set()
        for case_dir in case_dirs:
            patient_id = case_dir.name.split("__", 1)[0]
            if patient_id not in seen_patients:
                filtered.append(case_dir)
                seen_patients.add(patient_id)
        case_dirs = filtered
    case_dirs = case_dirs[:limit]
    for case_dir in case_dirs:
        for name in ("image.nii.gz", "mask.nii.gz"):
            if not (case_dir / name).is_file():
                raise FileNotFoundError(case_dir / name)
    return case_dirs


def load_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def save_rows(rows: list[dict[str, Any]], csv_path: Path, json_path: Path) -> None:
    temp_csv = csv_path.with_suffix(".csv.tmp")
    temp_json = json_path.with_suffix(".json.tmp")
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with temp_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temp_json.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    temp_csv.replace(csv_path)
    temp_json.replace(json_path)


def main() -> None:
    args = parse_args()
    nib, torch, torch_functional, resize_transform, sam_model_registry = load_runtime(
        args.medsam_repo
    )
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "results.csv"
    json_path = args.output_dir / "results.json"
    rows = load_rows(csv_path)
    completed = {(str(row["case_id"]), str(row["protocol"])) for row in rows}
    case_dirs = resolve_cases(
        args.cases_root,
        args.case_id,
        args.limit,
        one_per_patient=args.one_per_patient,
    )

    model = sam_model_registry["vit_b"](checkpoint=str(args.checkpoint)).to(args.device)
    model.eval()

    for case_dir in case_dirs:
        image, mask = load_case(case_dir, nib)
        plans = protocol_plans(mask, sample_key=case_dir.name)
        remaining = [item for item in plans if (case_dir.name, item[0]) not in completed]
        if not remaining:
            print(f"skip complete case: {case_dir.name}", flush=True)
            continue

        predictor = MedSAMAdapter(
            model,
            image,
            torch_module=torch,
            torch_functional=torch_functional,
            resize_transform=resize_transform,
            device=args.device,
            hu_min=args.hu_min,
            hu_max=args.hu_max,
        )
        print(f"case: {case_dir.name}", flush=True)
        for protocol, plan in remaining:
            start = time.perf_counter()
            result = evaluate(predictor, image, mask, plan)
            elapsed = time.perf_counter() - start
            rows.append(
                {
                    "case_id": case_dir.name,
                    "protocol": protocol,
                    **result.to_dict(),
                    "elapsed_seconds": round(elapsed, 3),
                }
            )
            completed.add((case_dir.name, protocol))
            save_rows(rows, csv_path, json_path)
            print(
                f"  {protocol}: dice={result.dice:.4f}, "
                f"manual={result.manual_boxes}, generated={result.generated_boxes} [saved]",
                flush=True,
            )

    print(f"results: {csv_path}")


if __name__ == "__main__":
    main()
