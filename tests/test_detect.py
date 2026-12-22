import numpy as np
import pytest

from deeplung.data.volume import Volume
from deeplung.detect import boxes_to_world, ras_grid, resample_ras

pytest.importorskip("torch")


def blob_volume(direction, center_ijk=(12, 7, 5), shape_zyx=(12, 20, 24)):
    array = np.full(shape_zyx, -1000, dtype=np.int16)
    x, y, z = center_ijk
    array[z - 1 : z + 2, y - 1 : y + 2, x - 1 : x + 2] = 100
    array[z, y, x] = 400
    return Volume(array, np.array([-50.0, 20.0, -300.0]), np.array([0.8, 0.7, 2.0]), direction)


@pytest.mark.parametrize(
    "direction",
    [np.eye(3), np.diag([-1.0, -1.0, 1.0]), np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1.0]])],
)
def test_resample_keeps_world_position(direction):
    volume = blob_volume(direction)
    expected = volume.voxel_to_world([12, 7, 5])
    hu, grid = resample_ras(volume, spacing=(0.5, 0.5, 0.5), chunk=7)
    assert tuple(hu.shape) == grid.shape
    peak = np.unravel_index(int(hu.argmax()), grid.shape)
    assert np.abs(grid.to_world(peak) - expected).max() <= 0.5
    assert float(hu.min()) == pytest.approx(-1000, abs=1)


def test_grid_points_right_anterior_superior():
    grid = ras_grid(blob_volume(np.eye(3)))
    # RAS en coordenadas LPS: x e y bajan, z sube
    assert grid.step[0] < 0 and grid.step[1] < 0 and grid.step[2] > 0


def test_boxes_to_world_uses_box_center():
    grid = ras_grid(blob_volume(np.eye(3)), spacing=(1.0, 1.0, 2.0))
    centers, sizes = boxes_to_world([[2, 4, 1, 6, 8, 3]], grid)
    np.testing.assert_allclose(centers[0], grid.to_world([4, 6, 2]))
    np.testing.assert_allclose(sizes[0], [4, 4, 4])
