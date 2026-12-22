"""Mide si el detector RetinaNet de MONAI cabe en la GPU local.

Arma la red igual que el bundle lung_nodule_ct_detection, carga sus pesos y mide memoria y
tiempo con datos sintéticos: inferencia por ventana deslizante y un paso de entrenamiento.
Todo en fp32 (las GTX 16xx dan problemas con fp16).

Uso (PowerShell, en la carpeta del proyecto):
    python scripts\\medir_detector.py data\\external\\monai_retinanet\\model.pt
"""

import argparse
import time

import torch
from monai.apps.detection.networks.retinanet_detector import RetinaNetDetector
from monai.apps.detection.networks.retinanet_network import (
    RetinaNet,
    resnet_fpn_feature_extractor,
)
from monai.apps.detection.utils.anchor_utils import AnchorGeneratorWithAnchorShape
from monai.networks.nets import resnet


def build_detector(device):
    backbone = resnet.resnet50(
        spatial_dims=3, n_input_channels=1, conv1_t_stride=[2, 2, 1], conv1_t_size=[7, 7, 7]
    )
    extractor = resnet_fpn_feature_extractor(backbone, 3, False, [1, 2], None)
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


def measure(fn, device):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    try:
        fn()
        torch.cuda.synchronize(device)
        return time.perf_counter() - start, torch.cuda.max_memory_allocated(device) / 2**20
    except torch.OutOfMemoryError:
        return None, None
    finally:
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", help="model.pt del bundle de MONAI")
    parser.add_argument("--solo", choices=["inferencia", "entrenamiento"])
    args = parser.parse_args()

    device = torch.device("cuda")
    torch.manual_seed(0)
    detector = build_detector(device)
    state = torch.load(args.weights, map_location=device, weights_only=True)
    state = state.get("model", state)
    detector.network.load_state_dict(state)
    n = sum(p.numel() for p in detector.network.parameters())
    free, total = torch.cuda.mem_get_info(device)
    print(
        f"{torch.cuda.get_device_name(device)}: {free / 2**20:.0f} MB libres de "
        f"{total / 2**20:.0f}; red con {n / 1e6:.1f} M parámetros, pesos cargados"
    )

    if args.solo != "entrenamiento":
        infer_benchmark(detector, device)
    if args.solo != "inferencia":
        train_benchmark(detector, device)


def windows_per_study(roi, shape=(512, 512, 256), overlap=0.25):
    count = 1
    for r, s in zip(roi, shape, strict=True):
        step = max(int(r * (1 - overlap)), 1)
        count *= 1 if s <= r else -(-(s - r) // step) + 1
    return count


def infer_benchmark(detector, device):
    # Una sola ventana de cada tamaño; el tiempo por estudio se calcula con el número de
    # ventanas de un estudio típico (512x512x256 a 0,703 x 0,703 x 1,25 mm)
    detector.eval()
    for roi in ([512, 512, 192], [256, 256, 128], [192, 192, 80]):
        detector.set_box_selector_parameters(
            score_thresh=0.02,
            topk_candidates_per_level=1000,
            nms_thresh=0.22,
            detections_per_img=300,
        )
        detector.set_sliding_window_inferer(
            roi_size=roi, overlap=0.25, sw_batch_size=1, mode="constant", device="cpu"
        )
        image = torch.rand(1, 1, *roi)

        def infer(image=image):
            with torch.no_grad():
                detector([image[0].to(device)], use_inferer=True)

        secs, mb = measure(infer, device)
        n = windows_per_study(roi)
        label = (
            "sin memoria"
            if mb is None
            else (f"{mb:.0f} MB, {secs:.1f} s por ventana, {n} ventanas, ~{secs * n:.0f} s/estudio")
        )
        print(f"inferencia, ventana {roi}: {label}", flush=True)


def train_benchmark(detector, device):
    # Entrenamiento: parche del bundle (192x192x80), lotes de 1 y 2
    detector.train()
    # Igual que train.json del bundle
    detector.set_atss_matcher(num_candidates=4, center_in_gt=False)
    detector.set_hard_negative_sampler(
        batch_size_per_image=64, positive_fraction=0.3, pool_size=20, min_neg=16
    )
    optimizer = torch.optim.SGD(detector.network.parameters(), lr=1e-4, momentum=0.9)
    for patch, batch in (([192, 192, 80], 1), ([192, 192, 80], 2), ([128, 128, 64], 4)):
        images = [torch.rand(1, *patch, device=device) for _ in range(batch)]
        targets = [
            {
                "box": torch.tensor([[60.0, 60.0, 30.0, 72.0, 72.0, 38.0]], device=device),
                "label": torch.zeros(1, dtype=torch.long, device=device),
            }
            for _ in range(batch)
        ]

        def step(images=images, targets=targets):
            for _ in range(3):
                losses = detector(images, targets)
                loss = losses["classification"] + losses["box_regression"]
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        secs, mb = measure(step, device)
        label = "sin memoria" if mb is None else f"{mb:.0f} MB, {secs / 3:.2f} s por paso"
        print(f"entrenamiento, parche {patch} x {batch}: {label}", flush=True)


if __name__ == "__main__":
    main()
