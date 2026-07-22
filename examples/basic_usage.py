"""A complete example with a tiny stand-in predictor."""

import numpy as np

from promptsegeval import evaluate, sparse_boxes

target = np.zeros((8, 64, 64), dtype=np.uint8)
target[2:7, 20:35, 25:42] = 1
image = target.astype(np.float32)

plan = sparse_boxes(target, every=3, padding=5)


def predictor(volume, z_index, box_xyxy):
    """Replace this function body with a call to MedSAM, SAM2, or another model."""

    x_min, y_min, x_max, y_max = box_xyxy
    predicted = np.zeros(volume.shape[1:3], dtype=bool)
    predicted[y_min:y_max, x_min:x_max] = (
        volume[z_index, y_min:y_max, x_min:x_max] > 0.5
    )
    return predicted


result = evaluate(predictor, image, target, plan)
print(result.to_dict())
