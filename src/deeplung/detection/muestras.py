"""Recortes de entrenamiento y aumento de datos, con la receta del bundle de MONAI.

El bundle carga el volumen completo y recorta con ``RandCropBoxByPosNegLabeld``. Aquí el recorte
se lee directo del .npy mapeado en memoria, así cada paso solo trae del disco la región que usa
(unos 12 MB en vez de 300). La regla es la misma: la mitad de los recortes contiene un nódulo
completo y la otra mitad cae en cualquier lugar del volumen. Después se aplican los aumentos del
bundle tal cual (zoom, reflejos, rotaciones, ruido, contraste).
"""

from __future__ import annotations

import numpy as np
import torch

from deeplung.detect import AIR, MONAI_WINDOW


def window(hu: np.ndarray) -> np.ndarray:
    low, high = MONAI_WINDOW
    return np.clip((hu.astype(np.float32) - low) / (high - low), 0, 1)


def crop_start(center, patch, shape) -> np.ndarray:
    """Esquina del recorte; si el volumen es menor que el recorte queda relleno de aire."""
    start = np.round(np.asarray(center) - np.asarray(patch) / 2).astype(int)
    high = np.maximum(np.asarray(shape) - np.asarray(patch), 0)
    return np.clip(start, 0, high)


def read_crop(image: np.ndarray, start, patch) -> np.ndarray:
    """Recorte (x, y, z) del volumen, rellenado con aire donde se sale."""
    start, patch = np.asarray(start), np.asarray(patch)
    out = np.full(tuple(patch), AIR, dtype=np.int16)
    end = np.minimum(start + patch, image.shape)
    src = tuple(slice(a, b) for a, b in zip(start, end, strict=True))
    dst = tuple(slice(0, b - a) for a, b in zip(start, end, strict=True))
    out[dst] = image[src]
    return out


def boxes_in_crop(boxes: np.ndarray, start, patch) -> np.ndarray:
    """Cajas cuyo centro cae en el recorte, en sus coordenadas y recortadas a sus bordes."""
    if len(boxes) == 0:
        return np.zeros((0, 6), dtype=np.float32)
    b = boxes - np.concatenate([start, start])
    center = (b[:, :3] + b[:, 3:]) / 2
    inside = ((center >= 0) & (center < np.asarray(patch))).all(axis=1)
    b = b[inside]
    b[:, :3] = np.maximum(b[:, :3], 0)
    b[:, 3:] = np.minimum(b[:, 3:], np.asarray(patch))
    return b.astype(np.float32)


def sample_crops(
    image: np.ndarray, boxes: np.ndarray, patch, n: int, rng: np.random.Generator, pos=0.5
) -> list[dict]:
    """``n`` recortes de un estudio: con probabilidad ``pos`` alrededor de un nódulo completo."""
    shape = np.asarray(image.shape)
    patch = np.asarray(patch)
    out = []
    for _ in range(n):
        if len(boxes) and rng.random() < pos:
            box = boxes[rng.integers(len(boxes))]
            size = box[3:] - box[:3]
            slack = np.maximum(patch - size, 0) / 2  # cuánto puede moverse sin cortar el nódulo
            center = (box[:3] + box[3:]) / 2 + rng.uniform(-slack, slack)
        else:
            center = rng.uniform(0, shape)
        start = crop_start(center, patch, shape)
        crop = read_crop(image, start, patch)
        local = boxes_in_crop(np.asarray(boxes, dtype=float).reshape(-1, 6), start, patch)
        out.append(
            {
                "image": torch.from_numpy(window(crop))[None],
                "box": torch.from_numpy(local),
                "label": torch.zeros(len(local), dtype=torch.long),
            }
        )
    return out


def augmentation(seed: int = 0):
    """Aumentos del bundle ``lung_nodule_ct_detection``, después del recorte."""
    from monai.apps.detection.transforms.dictionary import (
        BoxToMaskd,
        ClipBoxToImaged,
        MaskToBoxd,
        RandFlipBoxd,
        RandRotateBox90d,
        RandZoomBoxd,
    )
    from monai.transforms import (
        Compose,
        DeleteItemsd,
        EnsureTyped,
        RandAdjustContrastd,
        RandGaussianNoised,
        RandGaussianSmoothd,
        RandRotated,
        RandScaleIntensityd,
        RandShiftIntensityd,
    )

    keys = {"image_keys": "image", "box_keys": "box", "box_ref_image_keys": "image"}
    transform = Compose(
        [
            # El bundle también pasa label_keys, pero en MONAI 1.6 ese argumento termina en la
            # función de relleno y falla al alejar; las etiquetas no cambian con el zoom.
            RandZoomBoxd(
                **keys,
                prob=0.2,
                min_zoom=0.7,
                max_zoom=1.4,
                padding_mode="constant",
                keep_size=True,
            ),
            ClipBoxToImaged(
                box_keys="box", label_keys="label", box_ref_image_keys="image", remove_empty=True
            ),
            RandFlipBoxd(**keys, prob=0.5, spatial_axis=0),
            RandFlipBoxd(**keys, prob=0.5, spatial_axis=1),
            RandFlipBoxd(**keys, prob=0.5, spatial_axis=2),
            RandRotateBox90d(**keys, prob=0.75, max_k=3, spatial_axes=(0, 1)),
            BoxToMaskd(
                box_keys="box",
                label_keys="label",
                box_mask_keys="box_mask",
                box_ref_image_keys="image",
                min_fg_label=0,
                ellipse_mask=True,
            ),
            RandRotated(
                keys=["image", "box_mask"],
                mode=["nearest", "nearest"],
                prob=0.2,
                range_x=0.5236,
                range_y=0.5236,
                range_z=0.5236,
                keep_size=True,
                padding_mode="zeros",
            ),
            MaskToBoxd(
                box_keys="box", label_keys="label", box_mask_keys="box_mask", min_fg_label=0
            ),
            DeleteItemsd(keys="box_mask"),
            RandGaussianNoised(keys="image", prob=0.1, mean=0.0, std=0.1),
            RandGaussianSmoothd(
                keys="image",
                prob=0.1,
                sigma_x=(0.5, 1.0),
                sigma_y=(0.5, 1.0),
                sigma_z=(0.5, 1.0),
            ),
            RandScaleIntensityd(keys="image", factors=0.25, prob=0.15),
            RandShiftIntensityd(keys="image", offsets=0.1, prob=0.15),
            RandAdjustContrastd(keys="image", prob=0.3, gamma=(0.7, 1.5)),
            EnsureTyped(keys=["image", "box"], dtype=torch.float32, track_meta=False),
            EnsureTyped(keys="label", dtype=torch.long, track_meta=False),
        ]
    )
    transform.set_random_state(seed=seed)
    return transform
