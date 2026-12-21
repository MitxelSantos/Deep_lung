import tempfile
import unittest
from pathlib import Path

import numpy as np

from deeplung.data.volume import AIR_HU, Volume, read_mhd, window_hu


def rotation_z(degrees):
    a = np.radians(degrees)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def ball_volume(direction, center_voxel, radius=5.0):
    """Esfera de 0 HU en aire. Devuelve el volumen y el centro en el mundo."""
    origin, spacing = np.array([-20.0, 30.0, 5.0]), np.array([0.8, 0.8, 1.5])
    empty = Volume(np.zeros((40, 60, 60), np.int16), origin, spacing, direction)
    center = empty.voxel_to_world(center_voxel)
    z, y, x = np.indices(empty.array.shape)
    world = empty.voxel_to_world(np.stack([x, y, z], axis=-1))
    inside = np.linalg.norm(world - center, axis=-1) < radius
    array = np.where(inside, 0, -1000).astype(np.int16)
    return Volume(array, origin, spacing, direction), center


class VolumeTest(unittest.TestCase):
    def test_round_trip(self):
        spacing = np.array([0.5, 0.7, 2])
        volume = Volume(np.zeros((4, 5, 6)), np.array([1.0, 2, 3]), spacing, rotation_z(25))
        point = np.array([3.2, 1.1, 2.5])
        np.testing.assert_allclose(volume.world_to_voxel(volume.voxel_to_world(point)), point)

    def test_cube_centered_in_any_orientation(self):
        # El caso que fallaba en la tesis: estudios invertidos o rotados.
        for direction in (np.eye(3), np.diag([-1.0, -1.0, 1.0]), rotation_z(20)):
            volume, center = ball_volume(direction, [33, 24, 18])
            cube = volume.sample_cube(center, size=17)
            mass = cube - AIR_HU
            centroid = [(g * mass).sum() / mass.sum() for g in np.indices(cube.shape)]
            np.testing.assert_allclose(centroid, [8, 8, 8], atol=0.3)

    def test_axis_order_is_zyx(self):
        array = np.zeros((9, 9, 9), np.int16)
        array[6, 5, 4] = 100
        volume = Volume(array, np.zeros(3), np.ones(3), np.eye(3))
        self.assertEqual(volume.sample_cube([4, 4, 4], 5)[4, 3, 2], 100)

    def test_outside_is_air(self):
        volume = Volume(np.zeros((8, 8, 8), np.int16), np.zeros(3), np.ones(3), np.eye(3))
        self.assertTrue((volume.sample_cube([500, 0, 0], 4) == AIR_HU).all())
        border = volume.sample_cube([0, 4, 4], 5)
        self.assertTrue((border[:, :, 0] == AIR_HU).all())
        self.assertTrue((border[:, :, 2] == 0).all())

    def test_window(self):
        hu = np.array([-3000, -1000, -200, 600, 3000])
        np.testing.assert_allclose(window_hu(hu), [0, 0, 0.5, 1, 1])


class MhdTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "a.mhd"
        self.path.write_text(
            "NDims = 3\nBinaryDataByteOrderMSB = False\nCompressedData = False\n"
            "TransformMatrix = 0 1 0 -1 0 0 0 0 1\nOffset = 1 2 3\n"
            "ElementSpacing = 0.5 1 2\nDimSize = 2 3 4\nElementType = MET_SHORT\n"
            "ElementDataFile = a.raw\n",
            encoding="utf-8",
        )

    def test_reads_geometry(self):
        np.arange(24, dtype="<i2").tofile(self.path.with_suffix(".raw"))
        volume = read_mhd(self.path)
        self.assertEqual(volume.array.shape, (4, 3, 2))
        # El eje x de la imagen apunta a +y del mundo.
        np.testing.assert_allclose(volume.voxel_to_world([1, 0, 0]), [1, 2.5, 3])
        del volume  # libera el archivo en Windows

    def test_rejects_truncated(self):
        np.arange(20, dtype="<i2").tofile(self.path.with_suffix(".raw"))
        with self.assertRaises(ValueError):
            read_mhd(self.path)


if __name__ == "__main__":
    unittest.main()
