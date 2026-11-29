import base64
import os
import sys
import unittest

import cv2
import numpy as np

# Ensure pipeline/ is on sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scene_schema import validate_scene_graph
import server
import slam_core


class TestSlamPipeline(unittest.TestCase):
    def test_decode_base64_image_valid_and_invalid(self):
        img = np.zeros((32, 32, 3), dtype=np.uint8)
        img[:, :] = (10, 20, 30)
        ok, buf = cv2.imencode(".jpg", img)
        self.assertTrue(ok)
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        decoded = server.decode_base64_image(f"data:image/jpeg;base64,{b64}")
        self.assertIsNotNone(decoded)
        self.assertEqual(decoded.shape, (32, 32, 3))

        self.assertIsNone(server.decode_base64_image("not-valid-base64!!!"))
        self.assertIsNone(server.decode_base64_image(""))

    def test_disparity_to_metric_depth_finite_and_bounded(self):
        disp = np.linspace(0.0, 100.0, 64 * 64, dtype=np.float32).reshape(64, 64)
        depth = server.disparity_to_metric_depth(disp)
        self.assertEqual(depth.shape, disp.shape)
        self.assertTrue(np.isfinite(depth).all())
        self.assertGreaterEqual(float(depth.min()), 0.3)
        self.assertLessEqual(float(depth.max()), 10.0)

    def test_empty_frames_raises_value_error(self):
        with self.assertRaises(ValueError):
            slam_core.process_scan(server, {"frames": []})

    def test_regularize_room_sparse_does_not_crash(self):
        pts = np.random.default_rng(42).uniform(-1.0, 1.0, size=(200, 3))
        out, T = slam_core.regularize_room(pts)
        self.assertEqual(out.shape, pts.shape)
        self.assertTrue(np.isfinite(out).all())
        transformed = T(pts[:5])
        self.assertEqual(transformed.shape, (5, 3))

    def test_scene_schema_validation(self):
        bad = {"status": "error"}
        valid, errs = validate_scene_graph(bad)
        self.assertFalse(valid)
        self.assertGreater(len(errs), 0)

        good = {
            "status": "ok",
            "room_dimensions": {
                "width_m": 4.0,
                "depth_m": 3.5,
                "height_m": 2.6,
                "min_x": -2.0,
                "max_x": 2.0,
                "min_z": -1.75,
                "max_z": 1.75,
            },
            "gaussian_splats": {
                "count": 2,
                "positions": [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                "colors": [0.5, 0.5, 0.5, 0.8, 0.8, 0.8],
            },
            "pois": [],
            "obstacles": [],
        }
        valid, errs = validate_scene_graph(good)
        self.assertTrue(valid, msg=f"Unexpected errors: {errs}")


if __name__ == "__main__":
    unittest.main()
