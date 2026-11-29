import base64
import os
import sys
import unittest

import cv2
import numpy as np

# Ensure pipeline/ is on sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scene_schema import validate_scene_graph, validate_surface_mesh
from spatial_analysis import analyze_structure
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

    def test_invalid_camera_calibration_rejected(self):
        with self.assertRaises(ValueError):
            slam_core.SlamSession(server, hfov_deg=5.0)
        with self.assertRaises(ValueError):
            slam_core.SlamSession(server, cam_height_m=10.0)
        with self.assertRaises(ValueError):
            slam_core.SlamSession(server, z_far=0.5)

    def test_aspect_ratio_preserved_in_intrinsics(self):
        sess = slam_core.SlamSession(server, gw=96, gh=72, gray_w=320, gray_h=240)
        sess._configure_aspect(1280, 720)  # 16:9
        self.assertEqual(sess.gray_h, 180)
        self.assertEqual(sess.gh, 54)
        self.assertAlmostEqual(sess.K[0, 0], sess.K[1, 1], places=5)

    def test_low_texture_and_tracking_recovery_synthetic(self):
        class MockS:
            YOLO_MODEL = None
            @staticmethod
            def compute_raw_midas_inverse_depth(bgr, grid_w=96, grid_h=72):
                return np.full((grid_h, grid_w), 0.5, dtype=np.float32)

        rng = np.random.default_rng(7)
        tex = np.zeros((360, 640, 3), dtype=np.uint8)
        for y in range(0, 360, 24):
            for x in range(0, 640, 24):
                if ((x // 24) + (y // 24)) % 2 == 0:
                    tex[y:y+24, x:x+24] = 200
        tex = np.clip(tex.astype(np.int16) + rng.integers(-25, 25, tex.shape), 0, 255).astype(np.uint8)

        sess = slam_core.SlamSession(MockS, gw=64, gh=48)
        out1 = sess.process(tex, with_points=True)
        self.assertIsNotNone(out1)
        self.assertEqual(out1["telemetry"]["status_reason"], "initialized")

        out2 = sess.process(tex, with_points=False)
        self.assertIsNotNone(out2)
        self.assertEqual(out2["telemetry"]["translation_m"], 0.0)
        self.assertTrue(out2["telemetry"]["is_pure_rotation"])

        blank = np.full((360, 640, 3), 128, dtype=np.uint8)
        for _ in range(5):
            res = sess.process(blank, with_points=False)
            self.assertIsNone(res)
        self.assertEqual(sess.last_telemetry["status_reason"], "reseeded_after_loss")

    def test_surface_mesh_slanted_and_perpendicular_walls(self):
        xs, zs = np.meshgrid(np.linspace(0.0, 0.4, 6), np.linspace(0.0, 0.4, 6))
        floor = np.column_stack([xs.ravel(), np.zeros(36), zs.ravel()])
        xw, yw = np.meshgrid(np.linspace(0.0, 0.4, 6), np.linspace(0.0, 0.4, 6))
        wall = np.column_stack([xw.ravel(), yw.ravel(), np.zeros(36)])
        pts = np.vstack([floor, wall])
        mesh = slam_core.build_surface_mesh(pts, voxel_size=0.08)
        ok, errs = validate_surface_mesh(mesh)
        self.assertTrue(ok, msg=f"L-corner mesh failed: {errs}")
        self.assertGreater(mesh["triangle_count"], 10)
        self.assertGreater(mesh["quality"]["surface_area_m2"], 0.1)
        self.assertEqual(mesh["quality"]["connected_components"], 1)

    def test_spatial_analysis_read_only_and_detects_floor_wall(self):
        rng = np.random.default_rng(123)
        fx = rng.uniform(-1.0, 1.0, 400)
        fz = rng.uniform(-1.0, 1.0, 400)
        floor = np.column_stack([fx, np.zeros(400), fz])
        wx = rng.uniform(-1.0, 1.0, 400)
        wy = rng.uniform(0.3, 1.8, 400)
        wall = np.column_stack([wx, wy, np.full(400, -1.0)])
        pts = np.vstack([floor, wall])
        mesh = slam_core.build_surface_mesh(pts, voxel_size=0.09)
        pos_copy = pts.ravel().tolist()
        sg = {
            "status": "ok",
            "gaussian_splats": {"count": len(pts), "positions": list(pos_copy), "colors": [0.5] * (len(pts) * 3)},
            "surface_meshes": [mesh],
            "obstacles": [],
        }
        report = analyze_structure(sg)
        self.assertEqual(report["status"], "ok")
        self.assertTrue(report["read_only"])
        classes = {c["classification"] for c in report["candidates"]}
        self.assertIn("floor", classes)
        self.assertIn("wall", classes)
        self.assertEqual(sg["gaussian_splats"]["positions"], pos_copy)

    def test_observation_aware_fusion_counts_distinct_frames_not_duplicates(self):
        pts = np.array([[0.01, 0.01, 0.01]] * 100, dtype=np.float64)
        cols = np.full_like(pts, 0.5)
        # 100 duplicates from frame 1 -> must NOT count as multi-view
        _, _, stats_dup = slam_core.fuse_observations([
            {"frame_id": 1, "points": pts, "colors": cols, "tracking_confidence": 0.9}
        ], voxel_size=0.04, min_multiview_voxels=1)
        self.assertEqual(stats_dup["independent_frame_count"], 1)
        self.assertEqual(stats_dup["multiview_voxel_count"], 0)
        self.assertFalse(stats_dup["multiview_filter_applied"])

        # Same voxel observed from frame 1 and frame 2 -> multi-view support = 1 voxel
        _, _, stats_mv = slam_core.fuse_observations([
            {"frame_id": 1, "points": pts[:1], "colors": cols[:1], "tracking_confidence": 0.9},
            {"frame_id": 2, "points": pts[:1], "colors": cols[:1], "tracking_confidence": 0.8},
        ], voxel_size=0.04, min_multiview_voxels=1)
        self.assertEqual(stats_mv["independent_frame_count"], 2)
        self.assertEqual(stats_mv["multiview_voxel_count"], 1)
        self.assertTrue(stats_mv["multiview_filter_applied"])

    def test_close_parallel_surfaces_not_bridged_and_room_corner_preserved(self):
        # Two close parallel walls at z=0.0 and z=0.14m (within 2.6*0.08=0.208m)
        xs, ys = np.meshgrid(np.linspace(0.0, 0.48, 7), np.linspace(0.0, 0.48, 7))
        w1 = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(49)])
        w2 = np.column_stack([xs.ravel(), ys.ravel(), np.full(49, 0.14)])
        mesh_par = slam_core.build_surface_mesh(np.vstack([w1, w2]), voxel_size=0.08, normal_consistency=True)
        ok, errs = validate_surface_mesh(mesh_par)
        self.assertTrue(ok, msg=f"Parallel wall mesh invalid: {errs}")
        self.assertGreaterEqual(mesh_par["quality"]["connected_components"], 2)
        self.assertGreater(mesh_par["quality"]["rejected_inconsistent_triangles"], 0)

        # 3 perpendicular surfaces forming a room corner: floor (y=0) + wallA (z=0) + wallB (x=0)
        fx, fz = np.meshgrid(np.linspace(0.0, 0.48, 7), np.linspace(0.0, 0.48, 7))
        floor = np.column_stack([fx.ravel(), np.zeros(49), fz.ravel()])
        wa = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(49)])
        wb = np.column_stack([np.zeros(49), ys.ravel(), xs.ravel()])
        mesh_corner = slam_core.build_surface_mesh(np.vstack([floor, wa, wb]), voxel_size=0.08, normal_consistency=True)
        ok2, _ = validate_surface_mesh(mesh_corner)
        self.assertTrue(ok2)
        self.assertEqual(mesh_corner["quality"]["connected_components"], 1)

    def test_missing_rectangular_region_and_pose_consistency(self):
        # Floor 1.2m x 1.2m with a 0.5m x 0.5m rectangular hole in the center
        xs, zs = np.meshgrid(np.linspace(-0.6, 0.6, 16), np.linspace(-0.6, 0.6, 16))
        pts = np.column_stack([xs.ravel(), np.zeros(256), zs.ravel()])
        hole = (np.abs(pts[:, 0]) < 0.25) & (np.abs(pts[:, 2]) < 0.25)
        pts = pts[~hole]
        mesh = slam_core.build_surface_mesh(pts, voxel_size=0.08, normal_consistency=True)
        V = np.array(mesh["vertices"]).reshape(-1, 3)
        idx = np.array(mesh["indices"]).reshape(-1, 3)
        # No triangle centroid should fall inside the missing 0.3x0.3 inner hole
        centroids = V[idx].mean(axis=1)
        inside_hole = (np.abs(centroids[:, 0]) < 0.15) & (np.abs(centroids[:, 2]) < 0.15)
        self.assertEqual(int(inside_hole.sum()), 0)

        # Pose consistency loop-closure detection
        traj = [[0.0, 1.4, 0.0], [0.5, 1.4, 0.0], [1.0, 1.4, -0.5], [0.5, 1.4, -0.5], [0.1, 1.4, -0.1], [0.05, 1.4, 0.05]]
        pc = slam_core.analyze_pose_consistency(traj, [0.8] * len(traj))
        self.assertTrue(pc["loop_closure_candidate"])
        self.assertIsNotNone(pc["endpoint_drift_m"])

    def test_phase26_camera_config_and_honest_quality_metrics(self):
        class MockS:
            YOLO_MODEL = None

            @staticmethod
            def decode_base64_image(b64):
                return server.decode_base64_image(b64)

            @staticmethod
            def compute_raw_midas_inverse_depth(bgr, grid_w=128, grid_h=96):
                grad = np.linspace(0.2, 0.85, grid_w, dtype=np.float32)
                return np.tile(grad, (grid_h, 1))

            @staticmethod
            def detect_objects(bgr):
                return []

            @staticmethod
            def update_progress(*args, **kwargs):
                pass

        # init_pitch_deg validation
        with self.assertRaises(ValueError):
            slam_core.SlamSession(MockS, init_pitch_deg=95.0)

        sess = slam_core.SlamSession(MockS, hfov_deg=72.0, cam_height_m=1.55, init_pitch_deg=8.0, z_far=4.0)
        self.assertEqual(sess.init_pitch_deg, 8.0)

        # Synthetic textured frames for process_scan
        rng = np.random.default_rng(11)
        frames = []
        for idx in range(6):
            img = np.zeros((240, 320, 3), dtype=np.uint8)
            for y in range(0, 240, 24):
                for x in range(0, 320, 24):
                    if ((x // 24) + (y // 24)) % 2 == 0:
                        img[y:y+24, x:x+24] = 190
            img = np.clip(img.astype(np.int16) + rng.integers(-20, 20, img.shape), 0, 255).astype(np.uint8)
            cv2.rectangle(img, (30 + idx * 12, 40), (90 + idx * 12, 160), (200, 180, 140), -1)
            ok, buf = cv2.imencode(".jpg", img)
            self.assertTrue(ok)
            import base64
            b64 = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
            frames.append({
                "id": idx,
                "image_base64": b64,
                "yaw_deg": float(idx * 15.0),
                "pitch_deg": 0.0,
                "pos_x": float(idx * 0.35),
                "pos_z": float(idx * 0.4),
            })

        sg = slam_core.process_scan(
            MockS,
            {
                "frames": frames,
                "hfov_deg": 72.0,
                "cam_height_m": 1.55,
                "init_pitch_deg": 8.0,
                "range_m": 4.0,
                "measure_angles_from_optical_flow": False,
            },
        )
        self.assertIn("camera_config", sg)
        self.assertEqual(sg["camera_config"]["hfov_deg"], 72.0)
        self.assertEqual(sg["camera_config"]["cam_height_m"], 1.55)
        self.assertEqual(sg["camera_config"]["init_pitch_deg"], 8.0)
        self.assertEqual(sg["camera_config"]["range_m"], 4.0)

        q = sg["quality"]
        self.assertIsNone(q["coverage_estimate"])
        self.assertIsNone(q["scale_confidence"])
        self.assertEqual(q["scale_note"], "relative_assumed")
        self.assertIn("spatial_bin_density_pct", q)
        self.assertGreaterEqual(sg["room_dimensions"]["angular_coverage_deg"], 0.0)


    def test_phase27a_floor_alignment_cases_abcd(self):
        def make_room():
            fx, fz = np.meshgrid(np.linspace(-1.5, 1.5, 35), np.linspace(-1.5, 1.5, 35))
            floor = np.column_stack([fx.ravel(), np.zeros(fx.size), fz.ravel()])
            wx, wy = np.meshgrid(np.linspace(-1.5, 1.5, 30), np.linspace(0.05, 2.2, 25))
            wall1 = np.column_stack([wx.ravel(), wy.ravel(), np.full(wx.size, -1.5)])
            wall2 = np.column_stack([np.full(wx.size, 1.5), wy.ravel(), wx.ravel()])
            return np.vstack([floor, wall1, wall2])

        # Case A: Known horizontal floor + two perpendicular vertical walls
        room = make_room()
        Q_a, _, diag_a = slam_core.regularize_room_with_diagnostics(room)
        self.assertEqual(diag_a["status"], "accepted")
        self.assertLess(diag_a["angle_from_vertical_deg"], 1.0)
        self.assertTrue(diag_a["regularization_applied"])

        # Case B: Globally tilted room at 5, 10, 20, 30 degrees
        for deg in (5, 10, 20, 30):
            rad = np.radians(deg)
            Rx = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(rad), -np.sin(rad)], [0.0, np.sin(rad), np.cos(rad)]])
            tilted = room @ Rx.T
            Q_b, _, diag_b = slam_core.regularize_room_with_diagnostics(tilted)
            self.assertEqual(diag_b["status"], "accepted", msg=f"Failed at {deg} deg: {diag_b}")
            self.assertAlmostEqual(diag_b["applied_rotation_deg"], float(deg), delta=1.5)
            # Wall1 points (last 2*750 -> first 750 of walls) should be near z = const after alignment
            w1_after = Q_b[35 * 35 : 35 * 35 + 30 * 25]
            self.assertLess(float(np.std(w1_after[:, 2])), 0.05, msg=f"Wall1 distorted at {deg} deg")

        # Case C1: Small horizontal tabletop (0.35m x 0.35m) with tilted background points -> must reject small extent
        tx, tz = np.meshgrid(np.linspace(0.0, 0.35, 20), np.linspace(0.0, 0.35, 20))
        tabletop = np.column_stack([tx.ravel(), np.full(tx.size, 0.75), tz.ravel()])
        # Add sparse scattered points above
        rng = np.random.default_rng(99)
        bg = rng.uniform([-1.0, 0.8, -1.0], [1.0, 2.0, 1.0], size=(600, 3))
        Q_c1, _, diag_c1 = slam_core.regularize_room_with_diagnostics(np.vstack([tabletop, bg]))
        self.assertFalse(diag_c1["regularization_applied"])
        self.assertEqual(diag_c1["status"], "rejected_small_extent")

        # Case C2: Noisy floor (std 0.06m -> rms > 0.035m) -> must reject high residual
        fx, fz = np.meshgrid(np.linspace(-1.5, 1.5, 30), np.linspace(-1.5, 1.5, 30))
        noisy_floor = np.column_stack([fx.ravel(), rng.normal(0.0, 0.07, fx.size), fz.ravel()])
        Q_c2, _, diag_c2 = slam_core.regularize_room_with_diagnostics(noisy_floor)
        self.assertFalse(diag_c2["regularization_applied"])
        self.assertIn(diag_c2["status"], ("rejected_residual", "rejected_sparse"))

        # Case C3: Two competing horizontal planes with equal support -> must reject as ambiguous
        p1 = np.column_stack([fx.ravel(), np.zeros(fx.size), fz.ravel()])
        p2 = np.column_stack([fx.ravel(), np.full(fx.size, 0.25), fz.ravel()])
        upper = rng.uniform([-1.5, 1.0, -1.5], [1.5, 2.2, 1.5], size=(3000, 3))
        Q_c3, _, diag_c3 = slam_core.regularize_room_with_diagnostics(np.vstack([p1, p2, upper]))
        self.assertFalse(diag_c3["regularization_applied"])
        self.assertEqual(diag_c3["status"], "rejected_ambiguous")

        # Case D: Sparse / insufficient evidence -> preserves input geometry unchanged
        sparse = rng.uniform(-1.0, 1.0, size=(80, 3))
        Q_d, _, diag_d = slam_core.regularize_room_with_diagnostics(sparse)
        self.assertFalse(diag_d["regularization_applied"])
        np.testing.assert_allclose(Q_d, sparse)


    def test_phase27b_corridor_turns_pivots_sidelook_and_poor_tracking(self):
        import corridor_nav

        def make_poses(pts_xz, yaws=None, conf=0.9, trans=0.25, rot=0.0):
            poses = []
            for i, (x, z) in enumerate(pts_xz):
                poses.append({
                    "frame_id": i,
                    "position": [float(x), 1.4, float(z)],
                    "yaw_deg": float(yaws[i]) if yaws else 0.0,
                    "pitch_deg": 0.0,
                    "roll_deg": 0.0,
                    "tracking_confidence": conf,
                    "translation_m": trans,
                    "rot_deg": rot,
                    "parallax_px": 6.0,
                    "reliable": conf >= 0.45,
                })
            return poses

        # A. Straight hallway (0 turns, 1 corridor edge)
        straight = [(0.0, -0.25 * i) for i in range(16)]
        ta_a = corridor_nav.analyze_pose_history_and_turns(make_poses(straight))
        cg_a = corridor_nav.build_corridor_graph(make_poses(straight), ta_a)
        self.assertEqual(ta_a["turn_count"], 0)
        self.assertEqual(cg_a["edge_count"], 1)
        self.assertGreater(cg_a["edges"][0]["length_m"], 3.0)

        # B. L-shaped hallway (1 ~90-deg turn)
        l_pts = [(0.0, -0.25 * i) for i in range(10)] + [(0.25 * j, -2.25) for j in range(1, 10)]
        ta_b = corridor_nav.analyze_pose_history_and_turns(make_poses(l_pts))
        cg_b = corridor_nav.build_corridor_graph(make_poses(l_pts), ta_b)
        self.assertEqual(ta_b["turn_count"], 1)
        self.assertAlmostEqual(abs(ta_b["walking_turns"][0]["signed_angle_deg"]), 90.0, delta=15.0)
        self.assertEqual(cg_b["edge_count"], 2)

        # C. Acute / obtuse bend (~55 deg)
        ang = np.radians(55.0)
        acute_pts = [(0.0, -0.25 * i) for i in range(10)] + [
            (0.25 * j * np.sin(ang), -2.25 - 0.25 * j * np.cos(ang)) for j in range(1, 10)
        ]
        ta_c = corridor_nav.analyze_pose_history_and_turns(make_poses(acute_pts))
        self.assertEqual(ta_c["turn_count"], 1)
        self.assertAlmostEqual(abs(ta_c["walking_turns"][0]["signed_angle_deg"]), 55.0, delta=15.0)

        # E. Multiple-turn hallway (3 successive bends)
        multi = (
            [(0.0, -0.25 * i) for i in range(8)]
            + [(0.25 * j, -1.75) for j in range(1, 8)]
            + [(1.75, -1.75 - 0.25 * k) for k in range(1, 8)]
            + [(1.75 - 0.25 * m, -3.5) for m in range(1, 8)]
        )
        ta_e = corridor_nav.analyze_pose_history_and_turns(make_poses(multi))
        self.assertGreaterEqual(ta_e["turn_count"], 3)

        # F. Camera pivot (rotation without translation -> 0 walking turns, >= 1 pivot)
        pivot_poses = make_poses([(0.0, 0.0)] * 10, yaws=[i * 12.0 for i in range(10)], trans=0.01, rot=12.0)
        ta_f = corridor_nav.analyze_pose_history_and_turns(pivot_poses)
        self.assertEqual(ta_f["turn_count"], 0)
        self.assertGreaterEqual(ta_f["pivot_count"], 5)

        # G. Side-looking movement (yaw fixed at 0 while walking an L-shape)
        ta_g = corridor_nav.analyze_pose_history_and_turns(make_poses(l_pts, yaws=[0.0] * len(l_pts)))
        self.assertEqual(ta_g["turn_count"], 1)
        self.assertEqual(ta_g["walking_turns"][0]["classification"], "walking_turn")

        # H. Poor tracking (low-confidence poses rejected)
        poor = make_poses(l_pts, conf=0.2)
        ta_h = corridor_nav.analyze_pose_history_and_turns(poor)
        self.assertEqual(ta_h["reliable_pose_count"], 0)
        self.assertEqual(ta_h["turn_count"], 0)


if __name__ == "__main__":
    unittest.main()
