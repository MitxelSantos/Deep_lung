"""Detección de nódulos en el estudio completo con el RetinaNet de MONAI.

Reproduce el preprocesamiento del bundle ``lung_nodule_ct_detection``: orientación RAS,
remuestreo a 0,703125 x 0,703125 x 1,25 mm y ventana de -1024 a 300 HU llevada a [0, 1]. La
red recibe ejes (x, y, z) en RAS; las coordenadas que se devuelven son del mundo (LPS, mm),
las mismas de los CSV de LUNA16.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from deeplung.data.volume import Volume

MONAI_SPACING = (0.703125, 0.703125, 1.25)
MONAI_WINDOW = (-1024.0, 300.0)
AIR = -1024.0


@dataclass(frozen=True)
class Grid:
    """Rejilla RAS: el vóxel (i, j, k) está en ``start + (i, j, k) * step`` (LPS, mm)."""

    start: np.ndarray
    step: np.ndarray
    shape: tuple[int, int, int]

    def to_world(self, ijk) -> np.ndarray:
        return self.start + np.asarray(ijk, dtype=float) * self.step


def ras_grid(volume: Volume, spacing=MONAI_SPACING) -> Grid:
    """Rejilla que cubre el volumen, con el eje x hacia la derecha y el y hacia adelante.

    En LPS eso es x e y decrecientes y z creciente, como deja ``Orientationd(RAS)``.
    """
    n = np.array(volume.array.shape[::-1]) - 1  # último índice (x, y, z)
    corners = np.array([[i, j, k] for i in (0, n[0]) for j in (0, n[1]) for k in (0, n[2])])
    world = volume.voxel_to_world(corners)
    low, high = world.min(axis=0), world.max(axis=0)
    step = np.array([-spacing[0], -spacing[1], spacing[2]], dtype=float)
    start = np.array([high[0], high[1], low[2]])
    shape = tuple(int(v) for v in np.floor((high - low) / np.asarray(spacing) + 1e-6) + 1)
    return Grid(start, step, shape)


def resample_ras(
    volume: Volume, spacing=MONAI_SPACING, device="cpu", chunk: int = 8
) -> tuple[torch.Tensor, Grid]:
    """Remuestrea en HU sobre la rejilla RAS (interpolación trilineal, aire fuera).

    Devuelve un tensor float32 (x, y, z) en CPU. Se procesa por bloques de ``chunk``
    cortes en z, en float32, para no reservar la rejilla completa de coordenadas (con
    16 GB de RAM compartidos, la versión en float64 llegó a quedarse sin memoria).
    """
    grid = ras_grid(volume, spacing)
    source = torch.from_numpy(np.asarray(volume.array, dtype=np.float32)).to(device)
    source -= AIR  # el relleno con ceros queda en aire
    source = source[None, None]
    size = np.array(volume.array.shape[::-1], dtype=np.float32)  # (x, y, z)
    # Del índice de la rejilla al índice normalizado de la fuente, como una sola afín:
    # voxel = (start + ijk * step - origin) @ inv(D).T / spacing
    to_voxel = (np.diag(grid.step) @ np.linalg.inv(volume.direction).T) / volume.spacing
    offset = (grid.start - volume.origin) @ np.linalg.inv(volume.direction).T / volume.spacing
    scale = 2 / np.maximum(size - 1, 1)
    matrix = torch.as_tensor(to_voxel * scale, dtype=torch.float32)
    shift = torch.as_tensor(offset * scale - 1, dtype=torch.float32)
    nx, ny, nz = grid.shape
    i, j = torch.meshgrid(
        torch.arange(nx, dtype=torch.float32), torch.arange(ny, dtype=torch.float32), indexing="ij"
    )
    out = torch.empty(grid.shape, dtype=torch.float32)
    for k0 in range(0, nz, chunk):
        k = torch.arange(k0, min(k0 + chunk, nz), dtype=torch.float32)
        ijk = torch.stack(torch.broadcast_tensors(i[..., None], j[..., None], k[None, None]), -1)
        coords = (ijk @ matrix + shift).to(device)  # grid_sample usa (x, y, z) en [-1, 1]
        # grid_sample devuelve (D, H, W) en el orden de la rejilla, aquí (x, y, z)
        sampled = F.grid_sample(source, coords[None], align_corners=True, padding_mode="zeros")
        out[:, :, k0 : k0 + len(k)] = sampled[0, 0].cpu() + AIR
    return out, grid


def window_monai(hu: torch.Tensor, window=MONAI_WINDOW) -> torch.Tensor:
    low, high = window
    return ((hu - low) / (high - low)).clamp_(0, 1)


def build_monai_retinanet(device, backbone: str = "resnet50"):
    """RetinaNet tal como lo arma el bundle (sin cargar pesos).

    ``backbone`` es resnet50 como el bundle; resnet10 sirve para probar el entrenamiento en
    una GPU pequeña.
    """
    from monai.apps.detection.networks.retinanet_detector import RetinaNetDetector
    from monai.apps.detection.networks.retinanet_network import (
        RetinaNet,
        resnet_fpn_feature_extractor,
    )
    from monai.apps.detection.utils.anchor_utils import AnchorGeneratorWithAnchorShape
    from monai.networks.nets import resnet

    net = getattr(resnet, backbone)(
        spatial_dims=3, n_input_channels=1, conv1_t_stride=[2, 2, 1], conv1_t_size=[7, 7, 7]
    )
    extractor = resnet_fpn_feature_extractor(net, 3, False, [1, 2], None)
    network = RetinaNet(
        spatial_dims=3,
        num_classes=1,
        num_anchors=3,
        feature_extractor=extractor,
        size_divisible=[16, 16, 8],
        use_list_output=False,
    ).to(device)
    anchors = AnchorGeneratorWithAnchorShape(
        feature_map_scales=[1, 2, 4],
        base_anchor_shapes=[[6, 8, 4], [8, 6, 5], [10, 10, 6]],
    )
    detector = RetinaNetDetector(
        network=network,
        anchor_generator=anchors,
        spatial_dims=3,
        num_classes=1,
        size_divisible=[16, 16, 8],
    )
    detector.set_target_keys(box_key="box", label_key="label")
    return detector


def load_pretrained(weights, device, roi=(192, 192, 80), backbone: str = "resnet50"):
    """Detector listo para inferencia con los umbrales del bundle."""
    detector = build_monai_retinanet(device, backbone)
    state = torch.load(weights, map_location=device, weights_only=True)
    detector.network.load_state_dict(state.get("model", state))
    detector.eval()
    detector.set_box_selector_parameters(
        score_thresh=0.02, topk_candidates_per_level=1000, nms_thresh=0.22, detections_per_img=300
    )
    detector.set_sliding_window_inferer(
        roi_size=list(roi), overlap=0.25, sw_batch_size=1, mode="constant", device="cpu"
    )
    return detector


def boxes_to_world(boxes, grid: Grid) -> tuple[np.ndarray, np.ndarray]:
    """Cajas (x1, y1, z1, x2, y2, z2) en vóxeles RAS a centros y tamaños en mm."""
    b = np.asarray(boxes, dtype=float).reshape(-1, 6)
    centers = grid.to_world((b[:, :3] + b[:, 3:]) / 2)
    sizes = np.abs((b[:, 3:] - b[:, :3]) * grid.step)
    return centers, sizes


@torch.no_grad()
def detect(detector, volume: Volume, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centros (mm, LPS), tamaños (mm) y puntajes de las detecciones de un estudio."""
    hu, grid = resample_ras(volume)
    image = window_monai(hu)[None].to(device)
    out = detector([image], use_inferer=True)[0]
    centers, sizes = boxes_to_world(out["box"].cpu().numpy(), grid)
    return centers, sizes, out["label_scores"].cpu().numpy()
