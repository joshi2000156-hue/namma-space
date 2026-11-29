import base64
import os
import sys
import unittest

import cv2
import numpy as np

# Ensure pipeline/ is on sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scene_schema import validate_scene_graph, validate_surface_mesh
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

    def test_surface_mesh_empty_and_sparse(self):
        empty_mesh = slam_core.build_surface_mesh(np.zeros((0, 3)))
        self.assertEqual(empty_mesh["vertex_count"], 0)
        self.assertEqual(empty_mesh["triangle_count"], 0)
        self.assertTrue(empty_mesh["quality"]["is_partial"])
        ok, errs = validate_surface_mesh(empty_mesh)
        self.assertTrue(ok, msg=f"Empty mesh should be valid: {errs}")

        sparse = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.0, 0.1]])
        sparse_mesh = slam_core.build_surface_mesh(sparse)
        self.assertEqual(sparse_mesh["triangle_count"], 0)
        ok, _ = validate_surface_mesh(sparse_mesh)
        self.assertTrue(ok)

    def test_surface_mesh_nonfinite_and_duplicates(self):
        xs, zs = np.meshgrid(np.linspace(0.0, 0.4, 6), np.linspace(0.0, 0.4, 6))
        pts = np.column_stack([xs.ravel(), np.zeros(36), zs.ravel()])
        # Add duplicates and NaN/Inf rows
        pts = np.vstack([
            pts,
            pts,
            [[np.nan, 0.0, 0.0], [np.inf, -np.inf, 0.0], [1000.0, 0.0, 0.0]],
        ])
        mesh = slam_core.build_surface_mesh(pts, voxel_size=0.08)
        ok, errs = validate_surface_mesh(mesh)
        self.assertTrue(ok, msg=f"Mesh failed validation: {errs}")
        self.assertGreater(mesh["triangle_count"], 0)

    def test_surface_mesh_planar_and_disconnected_no_gap_bridging(self):
        # Two 5x5 planar patches separated by a 2.0m gap along X
        xs1, zs1 = np.meshgrid(np.linspace(0.0, 0.32, 5), np.linspace(0.0, 0.32, 5))
        p1 = np.column_stack([xs1.ravel(), np.zeros(25), zs1.ravel()])
        xs2, zs2 = np.meshgrid(np.linspace(2.32, 2.64, 5), np.linspace(0.0, 0.32, 5))
        p2 = np.column_stack([xs2.ravel(), np.zeros(25), zs2.ravel()])
        pts = np.vstack([p1, p2])
        cols = np.tile([0.2, 0.6, 0.9], (len(pts), 1))

        mesh = slam_core.build_surface_mesh(pts, cols, voxel_size=0.08)
        ok, errs = validate_surface_mesh(mesh)
        self.assertTrue(ok, msg=f"Disconnected mesh failed validation: {errs}")
        self.assertGreater(mesh["triangle_count"], 0)

        # Verify no triangle edge bridges the 2.0m gap
        V = np.array(mesh["vertices"]).reshape(-1, 3)
        idx = np.array(mesh["indices"]).reshape(-1, 3)
        for a, b, c in idx:
            self.assertLess(np.linalg.norm(V[a] - V[b]), 0.3)
            self.assertLess(np.linalg.norm(V[b] - V[c]), 0.3)
            self.assertLess(np.linalg.norm(V[a] - V[c]), 0.3)

    def test_surface_mesh_validator_rejects_bad_indices_and_finalize_live(self):
        bad_mesh = {
            "vertices": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            "indices": [0, 1, 5],  # out of bounds
            "vertex_count": 2,
            "triangle_count": 1,
        }
        ok, _ = validate_surface_mesh(bad_mesh)
        self.assertFalse(ok)

        xs, zs = np.meshgrid(np.linspace(0.0, 0.4, 6), np.linspace(0.0, 0.4, 6))
        pts = np.column_stack([xs.ravel(), np.zeros(36), zs.ravel()])
        res = slam_core.finalize_live_surface({
            "positions": pts.ravel().tolist(),
            "colors": np.full_like(pts, 0.5).ravel().tolist(),
            "voxel_size_m": 0.08,
        })
        self.assertEqual(res["status"], "ok")
        self.assertEqual(len(res["surface_meshes"]), 1)
        ok, errs = validate_surface_mesh(res["surface_meshes"][0])
        self.assertTrue(ok, msg=f"Live finalize mesh failed: {errs}")


if __name__ == "__main__":
    unittest.main()
