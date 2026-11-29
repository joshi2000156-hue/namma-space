#!/usr/bin/env python3
"""
Namma Space - Monocular RGB-D SLAM core (`pipeline/slam_core.py`)
=================================================================
Shared by the live endpoint (`/api/slam-depth`) and the offline video endpoint
(`/api/reconstruct-scan`, `reconstruct.py`).

Pipeline per frame
  1. KLT tracks features prev->curr (forward/backward checked).
  2. Essential matrix + RANSAC gives full 3-DoF rotation and translation direction
     (homography fallback for pure rotation).
  3. Translation magnitude is recovered from the previous frame's METRIC depth, so the scale
     chains frame to frame (monocular scale-drift control).
  4. MiDaS gives a per-frame relative inverse depth.  Its affine ambiguity (1/Z = a*d + b) is
     solved by robust least squares against the previous map transported into the new view
     -> every frame has depth consistent with the frames before it (no per-frame "breathing").
  5. The camera pose is accumulated as a FULL 3D pose (R_w, p_w) - yaw, pitch and roll.
  6. Depth is unprojected through the true pinhole model, edge/grazing pixels (the "streaks")
     are removed, and points are mapped into the viewer frame (x right, y up, -z forward).
  7. Offline: points are voxel-fused and voxels seen in only one view are dropped (floaters).
"""

import math

import cv2
import numpy as np

try:
    from .scene_schema import SCHEMA_VERSION, validate_scene_graph
    from .spatial_analysis import analyze_structure
except ImportError:
    from scene_schema import SCHEMA_VERSION, validate_scene_graph
    from spatial_analysis import analyze_structure

HFOV_DEG = 62.0
CAM_HEIGHT_M = 1.40
INIT_PITCH_DEG = 14.0  # phone is normally held tilted slightly down

FURNITURE = {"couch", "chair", "bed", "dining table", "tv", "laptop", "refrigerator", "potted plant"}


def _rot_x_down(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[1, 0, 0], [0, c, s], [0, -s, c]], dtype=np.float64)


def _fit_affine(d: np.ndarray, w: np.ndarray):
    """Robust fit of w = a*d + b. Returns (a, b) or None."""
    if len(d) < 15 or float(np.std(d)) < 0.04:
        return None
    mask = np.ones(len(d), dtype=bool)
    sol = None
    for _ in range(4):
        if mask.sum() < 12:
            return None
        A = np.stack([d[mask], np.ones(int(mask.sum()))], axis=1)
        sol = np.linalg.lstsq(A, w[mask], rcond=None)[0]
        res = np.abs(d * sol[0] + sol[1] - w)
        mad = float(np.median(res[mask])) + 1e-6
        mask = res < max(2.5 * 1.4826 * mad, 0.02)
    if sol is None or sol[0] <= 0:
        return None
    return float(sol[0]), float(sol[1])


class SlamSession:
    def __init__(
        self,
        S,
        z_far: float = 3.4,
        gw: int = 96,
        gh: int = 72,
        gray_w: int = 320,
        gray_h: int = 240,
        hfov_deg: float = HFOV_DEG,
        cam_height_m: float = CAM_HEIGHT_M,
        init_pitch_deg: float = INIT_PITCH_DEG,
    ):
        if not (20.0 <= float(hfov_deg) <= 120.0):
            raise ValueError(f"Invalid hfov_deg={hfov_deg}; expected [20, 120]")
        if not (0.2 <= float(cam_height_m) <= 3.5):
            raise ValueError(f"Invalid cam_height_m={cam_height_m}; expected [0.2, 3.5]")
        if not (1.5 <= float(z_far) <= 12.0):
            raise ValueError(f"Invalid z_far={z_far}; expected [1.5, 12.0]")
        if not (-60.0 <= float(init_pitch_deg) <= 60.0):
            raise ValueError(f"Invalid init_pitch_deg={init_pitch_deg}; expected [-60, 60]")

        self.S = S  # server module (owns the MiDaS / YOLO models)
        self.gw = int(gw)
        self.gh = int(gh)
        self.gray_w = int(gray_w)
        self.gray_h = int(gray_h)
        self.hfov_deg = float(hfov_deg)
        self.cam_height_m = float(cam_height_m)
        self.init_pitch_deg = float(init_pitch_deg)
        self.z_far = float(np.clip(z_far, 2.2, 6.0))
        self.z_near = max(0.55, self.z_far * 0.22)
        self._aspect_locked = False
        self._build_intrinsics()
        self.reset()

    def _build_intrinsics(self):
        self.f = (self.gray_w / 2.0) / math.tan(math.radians(self.hfov_deg) / 2.0)
        self.K = np.array(
            [[self.f, 0.0, (self.gray_w - 1) / 2.0], [0.0, self.f, (self.gray_h - 1) / 2.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self.Kinv = np.linalg.inv(self.K)

        fg = (self.gw / 2.0) / math.tan(math.radians(self.hfov_deg) / 2.0)
        u = (np.arange(self.gw) + 0.5 - self.gw / 2.0) / fg
        v = (np.arange(self.gh) + 0.5 - self.gh / 2.0) / fg
        uu, vv = np.meshgrid(u, v)
        self.rays = np.stack([uu, vv, np.ones_like(uu)], axis=-1).astype(np.float64)  # (gh, gw, 3)

    def _configure_aspect(self, src_w: int, src_h: int):
        if self._aspect_locked or src_w <= 0 or src_h <= 0:
            return
        aspect = src_w / float(src_h)
        self.gray_h = max(120, int(round(self.gray_w / aspect)) & ~1)
        self.gh = max(36, int(round(self.gw / aspect)) & ~1)
        self._build_intrinsics()
        self._aspect_locked = True

    def reset(self):
        self.prev_gray = None
        self.prev_Z = None
        self.ab = None
        self.R_w = _rot_x_down(self.init_pitch_deg)
        self.p_w = np.zeros(3)
        self.n = 0
        self.skipped = 0
        self.consecutive_skips = 0
        self.dist = 0.0
        self.trajectory = []
        self.yaw_history = []
        self.last_telemetry = {}

    # ------------------------------------------------------------------ geometry helpers
    def _Z_from_disp(self, disp, ab):
        a, b = ab
        return (1.0 / np.clip(a * disp + b, 0.12, 3.5)).astype(np.float64)

    def _sample(self, grid, pts):
        ui = np.clip((pts[:, 0] / self.gray_w * self.gw).astype(np.int32), 0, self.gw - 1)
        vi = np.clip((pts[:, 1] / self.gray_h * self.gh).astype(np.int32), 0, self.gh - 1)
        return grid[vi, ui]

    def _detect_grid_features(self, gray: np.ndarray) -> np.ndarray:
        """Detect well-distributed corner features across a 3x2 grid."""
        h, w = gray.shape[:2]
        pts_list = []
        rows, cols = 2, 3
        cell_h, cell_w = h // rows, w // cols
        per_cell = 90
        for r in range(rows):
            for c in range(cols):
                y0, y1 = r * cell_h, (r + 1) * cell_h if r < rows - 1 else h
                x0, x1 = c * cell_w, (c + 1) * cell_w if c < cols - 1 else w
                roi = gray[y0:y1, x0:x1]
                corners = cv2.goodFeaturesToTrack(roi, maxCorners=per_cell, qualityLevel=0.008, minDistance=7)
                if corners is not None and len(corners) > 0:
                    corners[:, 0, 0] += x0
                    corners[:, 0, 1] += y0
                    pts_list.append(corners)
        if not pts_list:
            return None
        return np.vstack(pts_list)

    def _register(self, gray, disp):
        pg = self.prev_gray
        p0 = self._detect_grid_features(pg)
        detected_count = int(len(p0)) if p0 is not None else 0
        if p0 is None or detected_count < 30:
            self.last_telemetry = {
                "detected_features": detected_count,
                "tracked_features": 0,
                "fb_failures": 0,
                "e_inliers": 0,
                "h_inliers": 0,
                "median_flow_px": 0.0,
                "parallax_px": 0.0,
                "translation_m": 0.0,
                "rot_deg": 0.0,
                "is_pure_rotation": False,
                "tracking_confidence": 0.0,
                "status_reason": "insufficient_texture",
            }
            return None

        lk = dict(winSize=(21, 21), maxLevel=4)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(pg, gray, p0, None, **lk)
        pb, stb, _ = cv2.calcOpticalFlowPyrLK(gray, pg, p1, None, **lk)
        if p1 is None or pb is None:
            self.last_telemetry = {
                "detected_features": detected_count,
                "tracked_features": 0,
                "fb_failures": detected_count,
                "e_inliers": 0,
                "h_inliers": 0,
                "median_flow_px": 0.0,
                "parallax_px": 0.0,
                "translation_m": 0.0,
                "rot_deg": 0.0,
                "is_pure_rotation": False,
                "tracking_confidence": 0.0,
                "status_reason": "optical_flow_failed",
            }
            return None

        fb = np.linalg.norm(p0 - pb, axis=2).ravel()
        ok = (st.ravel() == 1) & (stb.ravel() == 1) & (fb < 1.2)
        fb_failures = int(detected_count - int(ok.sum()))
        p0 = p0[ok].reshape(-1, 2).astype(np.float64)
        p1 = p1[ok].reshape(-1, 2).astype(np.float64)
        tracked_count = int(len(p0))
        median_flow = float(np.median(np.linalg.norm(p1 - p0, axis=1))) if tracked_count > 0 else 0.0

        if tracked_count < 25:
            self.last_telemetry = {
                "detected_features": detected_count,
                "tracked_features": tracked_count,
                "fb_failures": fb_failures,
                "e_inliers": 0,
                "h_inliers": 0,
                "median_flow_px": round(median_flow, 2),
                "parallax_px": 0.0,
                "translation_m": 0.0,
                "rot_deg": 0.0,
                "is_pure_rotation": False,
                "tracking_confidence": 0.0,
                "status_reason": "too_few_tracked_features",
            }
            return None

        R, tdir = None, None
        e_inliers, h_inliers = 0, 0
        inl = np.ones(tracked_count, dtype=bool)
        is_pure_rotation = False

        E, mask = cv2.findEssentialMat(p0, p1, self.K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
        if E is not None and mask is not None and E.shape[0] >= 3:
            n_in, Re, te, pm = cv2.recoverPose(E[:3], p0, p1, self.K, mask=mask.copy())
            e_inliers = int(n_in)
            if n_in >= 22:
                R, tdir, inl = Re, te.ravel(), pm.ravel() > 0

        if R is None:
            H, hm = cv2.findHomography(p0, p1, cv2.RANSAC, 2.0)
            if H is None:
                self.last_telemetry = {
                    "detected_features": detected_count,
                    "tracked_features": tracked_count,
                    "fb_failures": fb_failures,
                    "e_inliers": e_inliers,
                    "h_inliers": 0,
                    "median_flow_px": round(median_flow, 2),
                    "parallax_px": 0.0,
                    "translation_m": 0.0,
                    "rot_deg": 0.0,
                    "is_pure_rotation": False,
                    "tracking_confidence": 0.0,
                    "status_reason": "pose_estimation_failed",
                }
                return None
            h_inliers = int(hm.sum()) if hm is not None else tracked_count
            num_sols, Rs, _, _ = cv2.decomposeHomographyMat(H, self.K)
            if num_sols > 0 and Rs:
                # Pick valid rotation with smallest angle
                best_R, best_ang = None, 999.0
                for cand_R in Rs:
                    if np.linalg.det(cand_R) > 0.5:
                        ang = math.degrees(float(np.linalg.norm(cv2.Rodrigues(cand_R)[0])))
                        if ang < best_ang:
                            best_ang = ang
                            best_R = cand_R
                R = best_R
            if R is None:
                return None
            inl = hm.ravel() > 0 if hm is not None else inl
            is_pure_rotation = True

        rot_deg = math.degrees(float(np.linalg.norm(cv2.Rodrigues(R)[0])))
        inlier_count = int(inl.sum())
        if R[2, 2] < 0.5 or inlier_count < 15 or rot_deg > 35.0:
            self.last_telemetry = {
                "detected_features": detected_count,
                "tracked_features": tracked_count,
                "fb_failures": fb_failures,
                "e_inliers": e_inliers,
                "h_inliers": h_inliers,
                "median_flow_px": round(median_flow, 2),
                "parallax_px": 0.0,
                "translation_m": 0.0,
                "rot_deg": round(rot_deg, 2),
                "is_pure_rotation": is_pure_rotation,
                "tracking_confidence": 0.0,
                "status_reason": "excessive_motion_jump" if rot_deg > 35.0 else "low_inlier_support",
            }
            return None

        pi0, pi1 = p0[inl], p1[inl]
        ones = np.ones(len(pi0))
        n0 = (self.Kinv @ np.vstack([pi0.T, ones])).T
        n1 = (self.Kinv @ np.vstack([pi1.T, ones])).T
        m = (R @ n0.T).T
        parallax = float(np.median(np.linalg.norm((n1[:, :2] - m[:, :2] / np.maximum(1e-4, m[:, 2:3])) * self.f, axis=1)))
        Z0 = self._sample(self.prev_Z, pi0)

        s = 0.0
        if tdir is not None and parallax > 1.2 and not is_pure_rotation:
            a = np.cross(n1, m)
            b = np.cross(n1, np.tile(tdir, (len(n1), 1)))
            den = np.sum(b * b, axis=1)
            g = den > 1e-9
            sv = -Z0[g] * np.sum(a[g] * b[g], axis=1) / den[g]
            sv = sv[np.isfinite(sv) & (sv > 0)]
            if len(sv) >= 8:
                s = float(np.clip(np.median(sv), 0.0, 0.45))
        else:
            is_pure_rotation = True
        t = (tdir * s) if (tdir is not None and s > 0.0) else np.zeros(3)

        # Transport previous depth into the new camera -> affine-locked inverse depth
        X1 = (R @ (Z0[:, None] * n0).T).T + t
        z1 = X1[:, 2]
        good = z1 > 0.3
        d1 = self._sample(disp, pi1)
        ab = _fit_affine(d1[good].astype(np.float64), 1.0 / z1[good]) if good.sum() >= 15 else None
        if ab is None:
            ab = self.ab
        elif self.ab is not None and self.ab[0] > 1e-5:
            # Clamp single-frame scale jump to prevent MiDaS depth "breathing" / scale explosion
            ratio = ab[0] / self.ab[0]
            if ratio < 0.5 or ratio > 2.0:
                ab = self.ab

        inlier_ratio = inlier_count / max(1, tracked_count)
        rot_penalty = max(0.0, 1.0 - (rot_deg / 35.0) * 0.4)
        conf = round(float(np.clip((0.5 * min(1.0, inlier_count / 80.0) + 0.5 * inlier_ratio) * rot_penalty, 0.0, 1.0)), 3)
        if conf < 0.25:
            self.last_telemetry = {
                "detected_features": detected_count,
                "tracked_features": tracked_count,
                "fb_failures": fb_failures,
                "e_inliers": e_inliers,
                "h_inliers": h_inliers,
                "median_flow_px": round(median_flow, 2),
                "parallax_px": round(parallax, 2),
                "translation_m": 0.0,
                "rot_deg": round(rot_deg, 2),
                "is_pure_rotation": is_pure_rotation,
                "tracking_confidence": conf,
                "status_reason": "low_tracking_confidence",
            }
            return None

        status_reason = "pure_rotation" if is_pure_rotation else ("tracking_weak" if conf < 0.55 else "tracking_stable")
        self.last_telemetry = {
            "detected_features": detected_count,
            "tracked_features": tracked_count,
            "fb_failures": fb_failures,
            "e_inliers": e_inliers,
            "h_inliers": h_inliers,
            "median_flow_px": round(median_flow, 2),
            "parallax_px": round(parallax, 2),
            "translation_m": round(s, 3),
            "rot_deg": round(rot_deg, 2),
            "is_pure_rotation": is_pure_rotation,
            "tracking_confidence": conf,
            "status_reason": status_reason,
        }
        return R, t, ab, parallax

    # ------------------------------------------------------------------ main entry
    def process(self, bgr, with_points: bool = True):
        """Returns a dict (pose, points, colors, Z, telemetry) or None if tracking failed this frame."""
        S = self.S
        src_h, src_w = bgr.shape[:2]
        self._configure_aspect(src_w, src_h)
        std_h = max(200, int(round(512 * src_h / max(1, src_w))) & ~1)
        bgr_std = cv2.resize(bgr, (512, std_h), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(cv2.resize(bgr_std, (self.gray_w, self.gray_h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        disp = S.compute_raw_midas_inverse_depth(bgr_std, grid_w=self.gw, grid_h=self.gh).astype(np.float64)

        if self.prev_gray is None:
            inv_near, inv_far = 1.0 / self.z_near, 1.0 / self.z_far
            self.ab = (inv_near - inv_far, inv_far)
            Z = self._Z_from_disp(disp, self.ab)
            self.last_telemetry = {
                "detected_features": 0,
                "tracked_features": 0,
                "fb_failures": 0,
                "e_inliers": 0,
                "h_inliers": 0,
                "median_flow_px": 0.0,
                "parallax_px": 0.0,
                "translation_m": 0.0,
                "rot_deg": 0.0,
                "is_pure_rotation": False,
                "tracking_confidence": 1.0,
                "status_reason": "initialized",
            }
        else:
            reg = self._register(gray, disp)
            if reg is None or reg[2] is None:
                self.skipped += 1
                self.consecutive_skips += 1
                # Recovery: re-seed reference frame after 5 consecutive tracking losses
                if self.consecutive_skips >= 5:
                    self.prev_gray = gray
                    self.prev_Z = self._Z_from_disp(disp, self.ab)
                    self.consecutive_skips = 0
                    self.last_telemetry["status_reason"] = "reseeded_after_loss"
                return None
            self.consecutive_skips = 0
            R, t, ab, _ = reg
            self.ab = ab
            Z = self._Z_from_disp(disp, ab)
            dp = -R.T @ t  # camera-1 centre expressed in camera-0 frame
            self.p_w = self.p_w + self.R_w @ dp
            self.R_w = self.R_w @ R.T
            self.dist += float(np.linalg.norm(dp))

        self.prev_gray, self.prev_Z = gray, Z
        self.n += 1

        pos_v = self._to_viewer(self.p_w[None, :])[0]
        fwd = self.R_w[:, 2]
        fv = np.array([fwd[0], -fwd[1], -fwd[2]])
        yaw = math.atan2(-fv[0], -fv[2])
        pitch = math.asin(float(np.clip(fv[1], -1, 1)))
        self.yaw_history.append(yaw)
        self.trajectory.append([round(float(pos_v[0]), 3), round(float(pos_v[1]), 3), round(float(pos_v[2]), 3)])

        out = {
            "pos": pos_v,
            "yaw": yaw,
            "pitch": pitch,
            "Z": Z,
            "bgr_std": bgr_std,
            "telemetry": dict(self.last_telemetry),
        }
        if with_points:
            out["points"], out["colors"] = self._points(Z, bgr_std)
        return out

    def _to_viewer(self, pw):
        return np.stack([pw[:, 0], self.cam_height_m - pw[:, 1], -pw[:, 2]], axis=1)

    def _points(self, Z, bgr_std):
        # Remove steep depth discontinuities (streaks/needles) while preserving wall-floor continuity
        logz = np.log(Z)
        gy, gx = np.gradient(logz)
        bad = (np.hypot(gx, gy) > 0.11).astype(np.uint8)
        bad = cv2.dilate(bad, np.ones((2, 2), np.uint8)).astype(bool)
        bad[:1, :] = bad[-1:, :] = True
        bad[:, :1] = bad[:, -1:] = True
        keep = ~bad & (Z < self.z_far * 1.6)

        Xc = self.rays * Z[..., None]
        Xw = (self.R_w @ Xc.reshape(-1, 3).T).T + self.p_w
        Xv = self._to_viewer(Xw)
        rgb = cv2.cvtColor(cv2.resize(bgr_std, (self.gw, self.gh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        keep = keep.ravel() & (Xv[:, 1] > -0.4) & (Xv[:, 1] < 3.4)
        return Xv[keep].astype(np.float32), rgb.reshape(-1, 3)[keep].astype(np.uint8)

    def detect(self, out):
        """YOLO furniture detections localised with the session pose + metric depth."""
        S = self.S
        if S.YOLO_MODEL is None:
            return []
        bgr_std, Z = out["bgr_std"], out["Z"]
        h_img, w_img = bgr_std.shape[:2]
        dets = []
        for res in S.YOLO_MODEL.predict(bgr_std, conf=0.5, verbose=False):
            for box in res.boxes:
                name = S.YOLO_MODEL.names.get(int(box.cls[0]), "")
                if name not in FURNITURE:
                    continue
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
                gx1, gx2 = int(x1 / w_img * self.gw), int(x2 / w_img * self.gw)
                gy1, gy2 = int(y1 / h_img * self.gh), int(y2 / h_img * self.gh)
                cx_, cy_ = (gx1 + gx2) // 2, (gy1 + gy2) // 2
                qx, qy = max(1, (gx2 - gx1) // 5), max(1, (gy2 - gy1) // 5)
                patch = Z[max(0, cy_ - qy):cy_ + qy + 1, max(0, cx_ - qx):cx_ + qx + 1]
                if patch.size == 0:
                    continue
                z = float(np.median(patch))
                ray = self.rays[int(np.clip(cy_, 0, self.gh - 1)), int(np.clip(cx_, 0, self.gw - 1))]
                pw = self.R_w @ (ray * z) + self.p_w
                pv = self._to_viewer(pw[None, :])[0]
                spec = S.OBJECT_SPECS.get(name, {"label": name.title(), "category": "Landmark"})
                dets.append({
                    "class_name": name,
                    "label": spec["label"],
                    "category": spec["category"],
                    "depth_m": round(z, 2),
                    "distance_m": round(z, 2),
                    "confidence": round(float(box.conf[0]), 2),
                    "x": round(float(pv[0]), 2),
                    "y": round(float(max(0.25, pv[1])), 2),
                    "z": round(float(pv[2]), 2),
                })
        return dets


# ---------------------------------------------------------------------- room regularisation
def _align_rot(n, target):
    v = np.cross(n, target)
    s = float(np.linalg.norm(v))
    c = float(np.dot(n, target))
    if s < 1e-8:
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / (s * s))


def regularize_room(P: np.ndarray):
    """
    Levels the cloud with a RANSAC floor plane (fixes the unknown phone pitch), then snaps
    floor, ceiling and vertical walls onto clean planes (indoor rooms are made of planes).
    Returns (new_points, transform_fn) where transform_fn maps any (N,3) array the same way.
    """
    rng = np.random.default_rng(7)
    R_al, origin = np.eye(3), np.zeros(3)

    low = P[P[:, 1] < np.percentile(P[:, 1], 35)]
    if len(low) > 500:
        sub = low[rng.choice(len(low), min(len(low), 15000), replace=False)]
        best, bestn = None, 0
        for _ in range(250):
            a, b, c = sub[rng.choice(len(sub), 3, replace=False)]
            n = np.cross(b - a, c - a)
            nn = np.linalg.norm(n)
            if nn < 1e-9:
                continue
            n = n / nn
            if abs(n[1]) < 0.8:
                continue
            if n[1] < 0:
                n = -n
            cnt = int((np.abs((sub - a) @ n) < 0.05).sum())
            if cnt > bestn:
                best, bestn = (n, a), cnt
        if best is not None and bestn > 0.08 * len(sub):
            n, a = best
            R_al, origin = _align_rot(n, np.array([0.0, 1.0, 0.0])), a

    def T0(X):
        return (np.asarray(X, dtype=np.float64) - origin) @ R_al.T

    Q = T0(P)
    floor_y = float(np.median(Q[np.abs(Q[:, 1]) < 0.12, 1])) if np.any(np.abs(Q[:, 1]) < 0.12) else 0.0
    Q[:, 1] -= floor_y
    Q[np.abs(Q[:, 1]) < 0.07, 1] = 0.0

    # ceiling: strongest y-peak above 1.9 m
    ceil_y = None
    hi = Q[:, 1][(Q[:, 1] > 1.9) & (Q[:, 1] < 3.4)]
    if len(hi) > 0.02 * len(Q):
        hist, edges = np.histogram(hi, bins=np.arange(1.9, 3.42, 0.02))
        pk = int(np.argmax(hist))
        if hist[pk] > 0.01 * len(Q):
            ceil_y = float(edges[pk] + 0.01)
            m = np.abs(Q[:, 1] - ceil_y) < 0.08
            Q[m, 1] = ceil_y

    # vertical walls: 2D RANSAC lines in the x-z plane, points snapped onto the line
    top = (ceil_y - 0.2) if ceil_y else 2.3
    band = np.where((Q[:, 1] > 0.25) & (Q[:, 1] < top))[0]
    free = band.copy()
    for _ in range(6):
        if len(free) < 800:
            break
        cand = free[rng.choice(len(free), min(len(free), 20000), replace=False)]
        xz = Q[cand][:, [0, 2]]
        best, bestc = None, 0
        for _ in range(200):
            i, j = rng.choice(len(xz), 2, replace=False)
            d = xz[j] - xz[i]
            L = np.linalg.norm(d)
            if L < 0.5:
                continue
            nrm = np.array([-d[1], d[0]]) / L
            cnt = int((np.abs((xz - xz[i]) @ nrm) < 0.06).sum())
            if cnt > bestc:
                best, bestc = (xz[i].copy(), nrm), cnt
        if best is None or bestc < max(300, 0.05 * len(cand)):
            break
        p0, nrm = best
        dist = (Q[free][:, [0, 2]] - p0) @ nrm
        hit = np.abs(dist) < 0.06
        tdir = np.array([nrm[1], -nrm[0]])
        along = (Q[free][hit][:, [0, 2]] - p0) @ tdir
        if len(along) == 0 or (along.max() - along.min()) < 0.8:
            break
        idx = free[hit]
        if len(idx) >= 20:
            Q[idx, 0] -= dist[hit] * nrm[0]
            Q[idx, 2] -= dist[hit] * nrm[1]
        free = free[~hit]

    def T(X):
        X = np.asarray(X, dtype=np.float64)
        Y = T0(X)
        Y[:, 1] -= floor_y
        return Y

    return Q, T


def fuse_observations(
    observations: list,
    voxel_size: float = 0.035,
    min_multiview_voxels: int = 500,
    max_points: int = 240000,
) -> tuple:
    """
    Observation-aware multi-view voxel fusion.
    Counts distinct `frame_id` support per voxel (NOT raw point count) so 100 duplicate
    points from 1 frame count as 1 observation, not 100.
    Computes confidence-weighted voxel centroids and preserves legitimate single-view
    points when multi-view support is unavailable.
    Returns (Pm, Cm, stats_dict).
    """
    pts_list, col_list, fid_list, w_list = [], [], [], []
    distinct_frames = set()

    for obs in observations:
        pts = np.asarray(obs.get("points", []), dtype=np.float64)
        if pts.ndim == 1 and len(pts) % 3 == 0:
            pts = pts.reshape(-1, 3)
        if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
            continue

        cols = np.asarray(obs.get("colors", []), dtype=np.float64)
        if cols.ndim == 1 and len(cols) == len(pts) * 3:
            cols = cols.reshape(-1, 3)
        elif cols.shape != pts.shape:
            cols = np.full_like(pts, 0.72)

        valid = np.isfinite(pts).all(axis=1) & (np.abs(pts).max(axis=1) < 500.0) & np.isfinite(cols).all(axis=1)
        pts, cols = pts[valid], cols[valid]
        if len(pts) == 0:
            continue
        if cols.max() > 1.0:
            cols = cols / 255.0
        cols = np.clip(cols, 0.0, 1.0)

        fid = int(obs.get("frame_id", 0))
        conf = float(np.clip(obs.get("tracking_confidence", 1.0), 0.1, 1.0))
        distinct_frames.add(fid)
        pts_list.append(pts)
        col_list.append(cols)
        fid_list.append(np.full(len(pts), fid, dtype=np.int64))
        w_list.append(np.full(len(pts), conf, dtype=np.float64))

    if not pts_list:
        return np.zeros((0, 3)), np.zeros((0, 3)), {
            "raw_point_count": 0,
            "fused_voxel_count": 0,
            "independent_frame_count": 0,
            "multiview_voxel_count": 0,
            "single_view_voxel_count": 0,
            "multiview_ratio": 0.0,
            "multiview_filter_applied": False,
        }

    P = np.concatenate(pts_list)
    C = np.concatenate(col_list)
    F = np.concatenate(fid_list)
    W = np.concatenate(w_list)

    vs = float(max(0.01, voxel_size))
    keys = np.floor(P / vs).astype(np.int64)
    uniq_keys, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.ravel()
    nv = len(uniq_keys)

    # Count DISTINCT frame_ids per voxel (NOT raw point count)
    vf_pairs = np.column_stack([inv, F])
    uniq_vf = np.unique(vf_pairs, axis=0)
    frame_support = np.bincount(uniq_vf[:, 0], minlength=nv)

    # Confidence-weighted centroids
    w_sum = np.bincount(inv, weights=W, minlength=nv)
    w_safe = np.maximum(1e-9, w_sum)[:, None]
    Pm = np.stack([np.bincount(inv, weights=P[:, k] * W, minlength=nv) for k in range(3)], axis=1) / w_safe
    Cm = np.stack([np.bincount(inv, weights=C[:, k] * W, minlength=nv) for k in range(3)], axis=1) / w_safe

    mv_mask = frame_support >= 2
    mv_count = int(mv_mask.sum())
    sv_count = int(nv - mv_count)
    filter_applied = mv_count >= int(min_multiview_voxels)

    key_set = set(map(tuple, uniq_keys.tolist()))
    neighbor_counts = np.zeros(nv, dtype=np.int32)
    for vi, (kx, ky, kz) in enumerate(uniq_keys.tolist()):
        nb_c = 0
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if (dx or dy or dz) and (kx + dx, ky + dy, kz + dz) in key_set:
                        nb_c += 1
        neighbor_counts[vi] = nb_c

    if filter_applied:
        keep_mask = mv_mask | (neighbor_counts >= 3)
        outliers_rejected = int((~keep_mask).sum())
        Pm, Cm, support_sel = Pm[keep_mask], Cm[keep_mask], frame_support[keep_mask]
    else:
        keep_mask = neighbor_counts >= 1
        if int(keep_mask.sum()) >= max(4, int(0.5 * nv)):
            outliers_rejected = int((~keep_mask).sum())
            Pm, Cm, support_sel = Pm[keep_mask], Cm[keep_mask], frame_support[keep_mask]
        else:
            outliers_rejected = 0
            support_sel = frame_support

    if len(Pm) > max_points:
        top = np.argsort(-support_sel)[:max_points]
        Pm, Cm = Pm[top], Cm[top]
        support_sel = support_sel[top]

    strong_kept = int((support_sel >= 2).sum())
    weak_kept = int((support_sel < 2).sum())

    return Pm, Cm, {
        "raw_point_count": int(len(P)),
        "fused_voxel_count": int(len(Pm)),
        "independent_frame_count": int(len(distinct_frames)),
        "multiview_voxel_count": mv_count,
        "single_view_voxel_count": sv_count,
        "strong_multiview_kept": strong_kept,
        "weak_single_view_kept": weak_kept,
        "outliers_rejected": outliers_rejected,
        "multiview_ratio": round(mv_count / max(1, nv), 3),
        "multiview_filter_applied": bool(filter_applied),
    }


def analyze_pose_consistency(trajectory: list, confidences: list = None) -> dict:
    """Computes trajectory consistency & loop-closure candidate metrics without altering poses."""
    if not trajectory or len(trajectory) < 2:
        return {
            "total_distance_m": 0.0,
            "endpoint_drift_m": None,
            "loop_closure_candidate": False,
            "max_step_m": 0.0,
            "mean_tracking_confidence": round(float(np.mean(confidences)), 3) if confidences else None,
            "min_tracking_confidence": round(float(np.min(confidences)), 3) if confidences else None,
        }

    T = np.asarray(trajectory, dtype=np.float64)
    steps = np.linalg.norm(np.diff(T, axis=0), axis=1)
    total_dist = float(np.sum(steps))
    max_step = float(np.max(steps)) if len(steps) else 0.0

    loop_candidate = False
    endpoint_drift = None
    if len(T) >= 6 and total_dist > 1.0:
        early = T[: max(2, len(T) // 3)]
        late = T[max(2, (2 * len(T)) // 3) :]
        dists = np.linalg.norm(late[:, None, :] - early[None, :, :], axis=2)
        min_revisit = float(np.min(dists))
        if min_revisit < 0.45:
            loop_candidate = True
            endpoint_drift = round(min_revisit, 3)

    return {
        "total_distance_m": round(total_dist, 3),
        "endpoint_drift_m": endpoint_drift,
        "loop_closure_candidate": bool(loop_candidate),
        "max_step_m": round(max_step, 3),
        "mean_tracking_confidence": round(float(np.mean(confidences)), 3) if confidences else None,
        "min_tracking_confidence": round(float(np.min(confidences)), 3) if confidences else None,
    }


def _empty_surface_mesh(confidence: float = 0.0, voxel_size: float = 0.08) -> dict:
    return {
        "vertices": [],
        "indices": [],
        "normals": [],
        "colors": [],
        "vertex_count": 0,
        "triangle_count": 0,
        "coordinate_system": "right-handed",
        "units": "meters",
        "quality": {
            "confidence": round(float(confidence), 3),
            "is_partial": True,
            "voxel_size_m": round(float(voxel_size), 3),
            "coverage_ratio": 0.0,
        },
    }


def build_surface_mesh(
    points: np.ndarray,
    colors: np.ndarray = None,
    voxel_size: float = 0.08,
    max_voxels: int = 35000,
    normal_consistency: bool = True,
) -> dict:
    """
    Reconstructs a conservative, gap-respecting triangle surface mesh from fused 3D points
    using sparse voxel-centroid meshing. Never fabricates unseen walls/floors/ceilings.
    """
    P = np.asarray(points, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] != 3 or len(P) == 0:
        return _empty_surface_mesh(0.0, voxel_size)

    valid = np.isfinite(P).all(axis=1) & (np.abs(P).max(axis=1) < 500.0)
    if colors is not None:
        C = np.asarray(colors, dtype=np.float64)
        if C.shape == P.shape:
            valid &= np.isfinite(C).all(axis=1)
            C = C[valid]
            if len(C) > 0 and C.max() > 1.0:
                C = C / 255.0
            C = np.clip(C, 0.0, 1.0)
        else:
            C = None
    else:
        C = None

    P = P[valid]
    if len(P) < 9:
        return _empty_surface_mesh(0.0, voxel_size)
    if C is None:
        C = np.full_like(P, 0.72)

    vs = float(max(0.02, voxel_size))
    keys = np.floor(P / vs).astype(np.int64)
    uniq_keys, inv, cnt = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    nv = len(uniq_keys)

    # Adaptively coarsen voxel size if cloud exceeds max_voxels budget
    if nv > max_voxels:
        scale_up = (nv / max_voxels) ** (1.0 / 3.0)
        vs = round(vs * scale_up, 3)
        keys = np.floor(P / vs).astype(np.int64)
        uniq_keys, inv, cnt = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
        nv = len(uniq_keys)

    if nv < 4:
        return _empty_surface_mesh(0.0, vs)

    inv = inv.ravel()
    cf = cnt.astype(np.float64)
    V = np.stack([np.bincount(inv, P[:, k], nv) for k in range(3)], axis=1) / cf[:, None]
    VC = np.stack([np.bincount(inv, C[:, k], nv) for k in range(3)], axis=1) / cf[:, None]

    # Map integer voxel coordinates -> vertex index
    voxel_map = {tuple(int(x) for x in k): idx for idx, k in enumerate(uniq_keys)}

    # Local PCA surface normals & planarity per voxel for surface consistency
    N_local = np.zeros_like(V)
    planarity = np.zeros(nv, dtype=np.float64)
    if normal_consistency and nv >= 6:
        nb_r2 = (1.55 * vs) ** 2
        for (x, y, z), vid in voxel_map.items():
            v_cur = V[vid]
            nb_ids = []
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        nid = voxel_map.get((x + dx, y + dy, z + dz))
                        if nid is not None:
                            d = V[nid] - v_cur
                            if np.dot(d, d) <= nb_r2:
                                nb_ids.append(nid)
            if len(nb_ids) >= 4:
                pts_nb = V[nb_ids]
                centered = pts_nb - pts_nb.mean(axis=0)
                cov = centered.T @ centered
                eigvals, eigvecs = np.linalg.eigh(cov)
                N_local[vid] = eigvecs[:, 0]
                if eigvals[2] > 1e-9:
                    planarity[vid] = (eigvals[1] - eigvals[0]) / eigvals[2]

    max_edge_sq = (2.6 * vs) ** 2
    seen_tris = set()
    tris = []
    rejected_inconsistent = 0
    degenerate_rejected = 0
    incident_tri_counts = np.zeros(nv, dtype=np.int32)

    def _edge_consistent(u_idx: int, v_idx: int) -> bool:
        if not normal_consistency:
            return True
        if planarity[u_idx] > 0.25 and planarity[v_idx] > 0.25:
            diff = V[v_idx] - V[u_idx]
            dist = float(np.linalg.norm(diff))
            if dist > 1e-6:
                u_dir = diff / dist
                p2p_u = abs(float(np.dot(u_dir, N_local[u_idx])))
                p2p_v = abs(float(np.dot(u_dir, N_local[v_idx])))
                # Reject edges jumping perpendicularly between two close parallel surfaces
                # (90-deg corners have p2p ~ 0 on at least one side, so corners are preserved!)
                if p2p_u > 0.72 and p2p_v > 0.72:
                    return False
        return True

    def _try_add_tri(a: int, b: int, c: int):
        nonlocal rejected_inconsistent, degenerate_rejected
        if a == b or b == c or a == c:
            return
        key = tuple(sorted((a, b, c)))
        if key in seen_tris:
            return
        va, vb, vc = V[a], V[b], V[c]
        e1 = vb - va
        e2 = vc - va
        e3 = vc - vb
        d1, d2, d3 = float(np.dot(e1, e1)), float(np.dot(e2, e2)), float(np.dot(e3, e3))
        if d1 > max_edge_sq or d2 > max_edge_sq or d3 > max_edge_sq:
            return
        cross = np.cross(e1, e2)
        cross_sq = float(np.dot(cross, cross))
        max_e2 = max(d1, d2, d3)
        if cross_sq < 1e-12 or (max_e2 > 1e-9 and (0.5 * math.sqrt(cross_sq) / max_e2) < 0.04):
            degenerate_rejected += 1
            return
        if not (_edge_consistent(a, b) and _edge_consistent(b, c) and _edge_consistent(a, c)):
            rejected_inconsistent += 1
            return
        seen_tris.add(key)
        # Orient triangle consistently with local PCA normal if available
        n_avg = N_local[a] + N_local[b] + N_local[c]
        if float(np.dot(n_avg, n_avg)) > 1e-9 and float(np.dot(cross, n_avg)) < 0.0:
            tris.append((a, c, b))
        else:
            tris.append((a, b, c))
        incident_tri_counts[a] += 1
        incident_tri_counts[b] += 1
        incident_tri_counts[c] += 1

    def _emit_quad_or_tri(i0, i1, i2, i3):
        present = [idx for idx in (i0, i1, i2, i3) if idx is not None]
        if len(present) == 4:
            _try_add_tri(i0, i1, i2)
            _try_add_tri(i0, i2, i3)
        elif len(present) == 3:
            _try_add_tri(present[0], present[1], present[2])

    for (x, y, z), i000 in voxel_map.items():
        # 3 orthogonal 2x2 planes
        ix1 = voxel_map.get((x + 1, y, z))
        iy1 = voxel_map.get((x, y + 1, z))
        iz1 = voxel_map.get((x, y, z + 1))

        ixy = voxel_map.get((x + 1, y + 1, z))
        ixz = voxel_map.get((x + 1, y, z + 1))
        iyz = voxel_map.get((x, y + 1, z + 1))

        xy_ok = ix1 is not None and iy1 is not None and ixy is not None
        xz_ok = ix1 is not None and iz1 is not None and ixz is not None
        yz_ok = iy1 is not None and iz1 is not None and iyz is not None

        _emit_quad_or_tri(i000, ix1, ixy, iy1)
        _emit_quad_or_tri(i000, ix1, ixz, iz1)
        _emit_quad_or_tri(i000, iy1, iyz, iz1)

        # 2 diagonal vertical planes for 45-deg angled walls (only if orthogonal planes didn't span)
        if not xy_ok and not yz_ok:
            ixyz = voxel_map.get((x + 1, y + 1, z + 1))
            if ixz is not None and iy1 is not None and ixyz is not None:
                _emit_quad_or_tri(i000, ixz, ixyz, iy1)
            if ix1 is not None and iz1 is not None and iyz is not None and ixy is not None:
                _emit_quad_or_tri(ix1, iz1, iyz, ixy)

        # Sloped horizontal/ramp planes (for grazing floors/ramps without bowtie self-intersections)
        if not xz_ok and not xy_ok and iz1 is not None:
            ixyz = voxel_map.get((x + 1, y + 1, z + 1))
            if ixy is not None and ixyz is not None:
                _emit_quad_or_tri(i000, ixy, ixyz, iz1)
        if not xz_ok and not yz_ok and ix1 is not None:
            ixyz = voxel_map.get((x + 1, y + 1, z + 1))
            if iyz is not None and ixyz is not None:
                _emit_quad_or_tri(i000, ix1, ixyz, iyz)

    # Local 2D tangent-plane triangulation for under-triangulated angled/curved surfaces
    if normal_consistency and nv >= 6:
        nb_r2_tan = (1.75 * vs) ** 2
        for (x, y, z), vid in voxel_map.items():
            if incident_tri_counts[vid] >= 2 or planarity[vid] < 0.20:
                continue
            n_cur = N_local[vid]
            if float(np.dot(n_cur, n_cur)) < 0.5:
                continue
            v_cur = V[vid]
            ref = np.array([1.0, 0.0, 0.0]) if abs(n_cur[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
            u_ax = np.cross(n_cur, ref)
            u_norm = float(np.linalg.norm(u_ax))
            if u_norm < 1e-9:
                continue
            u_ax /= u_norm
            v_ax = np.cross(n_cur, u_ax)
            ang_nbs = []
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        if dx == 0 and dy == 0 and dz == 0:
                            continue
                        nid = voxel_map.get((x + dx, y + dy, z + dz))
                        if nid is None:
                            continue
                        diff = V[nid] - v_cur
                        if float(np.dot(diff, diff)) <= nb_r2_tan:
                            ang = math.atan2(float(np.dot(diff, v_ax)), float(np.dot(diff, u_ax)))
                            ang_nbs.append((ang, nid))
            if len(ang_nbs) < 3:
                continue
            ang_nbs.sort(key=lambda item: item[0])
            m_nb = len(ang_nbs)
            for k_nb in range(m_nb):
                a1, id1 = ang_nbs[k_nb]
                a2, id2 = ang_nbs[(k_nb + 1) % m_nb]
                da = (a2 - a1) % (2.0 * math.pi)
                if da < 2.2:
                    _try_add_tri(vid, id1, id2)

    if len(tris) < 2:
        return _empty_surface_mesh(0.0, vs)

    tri_arr = np.asarray(tris, dtype=np.int64)
    used_verts, remap = np.unique(tri_arr.ravel(), return_inverse=True)
    tri_remapped = remap.reshape(-1, 3)
    V_out = V[used_verts]
    C_out = VC[used_verts]

    # Compute area-weighted vertex normals and surface area
    v0 = V_out[tri_remapped[:, 0]]
    v1 = V_out[tri_remapped[:, 1]]
    v2 = V_out[tri_remapped[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)
    tri_areas = 0.5 * np.linalg.norm(face_normals, axis=1)
    surface_area_m2 = float(np.sum(tri_areas))
    vert_normals = np.zeros_like(V_out)
    for corner in range(3):
        np.add.at(vert_normals, tri_remapped[:, corner], face_normals)

    n_norms = np.linalg.norm(vert_normals, axis=1, keepdims=True)
    bad_n = (n_norms[:, 0] < 1e-9) | ~np.isfinite(n_norms[:, 0])
    vert_normals[~bad_n] /= n_norms[~bad_n]
    vert_normals[bad_n] = np.array([0.0, 1.0, 0.0])

    # Count connected mesh components via BFS over vertex adjacency
    adj = [[] for _ in range(len(V_out))]
    for a, b, c in tri_remapped:
        adj[a].extend((b, c))
        adj[b].extend((a, c))
        adj[c].extend((a, b))
    visited = np.zeros(len(V_out), dtype=bool)
    connected_components = 0
    for start_v in range(len(V_out)):
        if visited[start_v]:
            continue
        connected_components += 1
        stack = [start_v]
        visited[start_v] = True
        while stack:
            cur = stack.pop()
            for nb in adj[cur]:
                if not visited[nb]:
                    visited[nb] = True
                    stack.append(nb)

    # Edge length & normal consistency diagnostics
    e1_len = np.linalg.norm(v1 - v0, axis=1)
    e2_len = np.linalg.norm(v2 - v0, axis=1)
    e3_len = np.linalg.norm(v2 - v1, axis=1)
    all_edges = np.concatenate([e1_len, e2_len, e3_len])
    avg_edge_length_m = round(float(np.mean(all_edges)), 4) if len(all_edges) > 0 else 0.0
    max_edge_length_m = round(float(np.max(all_edges)), 4) if len(all_edges) > 0 else 0.0

    fn_norms = np.linalg.norm(face_normals, axis=1, keepdims=True)
    fn_unit = np.divide(face_normals, np.maximum(1e-9, fn_norms))
    avg_vn = vert_normals[tri_remapped[:, 0]] + vert_normals[tri_remapped[:, 1]] + vert_normals[tri_remapped[:, 2]]
    avg_vn_unit = np.divide(avg_vn, np.maximum(1e-9, np.linalg.norm(avg_vn, axis=1, keepdims=True)))
    normal_consistency_ratio = round(float(np.mean(np.abs(np.sum(fn_unit * avg_vn_unit, axis=1)))), 3)

    triangulated_vertex_ratio = float(len(used_verts) / max(1, nv))
    mesh_density = float(len(tri_remapped) / max(0.01, surface_area_m2))
    # Honest geometric confidence (never claims 99% on partial monocular scans)
    confidence = round(min(0.85, 0.25 + 0.45 * triangulated_vertex_ratio + 0.15 * min(1.0, surface_area_m2 / 10.0)), 3)
    is_partial = triangulated_vertex_ratio < 0.75 or len(tris) < 50

    return {
        "vertices": np.round(V_out, 3).ravel().tolist(),
        "indices": tri_remapped.ravel().astype(int).tolist(),
        "normals": np.round(vert_normals, 3).ravel().tolist(),
        "colors": np.round(C_out, 3).ravel().tolist(),
        "vertex_count": int(len(V_out)),
        "triangle_count": int(len(tri_remapped)),
        "coordinate_system": "right-handed",
        "units": "meters",
        "quality": {
            "confidence": confidence,
            "is_partial": bool(is_partial),
            "voxel_size_m": round(vs, 3),
            "triangulated_vertex_ratio": round(triangulated_vertex_ratio, 3),
            "fused_point_coverage_pct": round(triangulated_vertex_ratio * 100.0, 1),
            "surface_area_m2": round(surface_area_m2, 2),
            "connected_components": int(connected_components),
            "mesh_density_tri_per_m2": round(mesh_density, 1),
            "avg_edge_length_m": avg_edge_length_m,
            "max_edge_length_m": max_edge_length_m,
            "normal_consistency_ratio": normal_consistency_ratio,
            "degenerate_triangle_count": int(degenerate_rejected),
            "rejected_inconsistent_triangles": int(rejected_inconsistent),
            "observed_coverage": "unknown",
            "scale_note": "relative_assumed",
        },
    }


def finalize_live_surface(payload: dict) -> dict:
    """
    Shared observation-aware finalization for live scanning.
    Accepts `observations` (frame-indexed batches with frame_id, tracking_confidence, points, colors)
    or legacy flat `positions`/`colors` (+ optional `frame_ids`), runs `fuse_observations()`,
    and builds a validated surface mesh.
    """
    voxel_size = float(payload.get("voxel_size_m", 0.08))
    observations = payload.get("observations")
    trajectory = payload.get("trajectory") or []

    if not observations:
        pos_flat = payload.get("positions", [])
        col_flat = payload.get("colors", [])
        frame_ids = payload.get("frame_ids")
        if not pos_flat or len(pos_flat) < 27 or len(pos_flat) % 3 != 0:
            return {"status": "ok", "surface_meshes": [_empty_surface_mesh(0.0, voxel_size)]}

        P = np.asarray(pos_flat, dtype=np.float64).reshape(-1, 3)
        C = (
            np.asarray(col_flat, dtype=np.float64).reshape(-1, 3)
            if col_flat and len(col_flat) == len(pos_flat)
            else np.full_like(P, 0.72)
        )
        if frame_ids and len(frame_ids) == len(P):
            fids = np.asarray(frame_ids, dtype=np.int64)
            observations = []
            for fid in np.unique(fids):
                m = fids == fid
                observations.append({
                    "frame_id": int(fid),
                    "points": P[m],
                    "colors": C[m],
                    "tracking_confidence": 1.0,
                })
        else:
            observations = [{"frame_id": 0, "points": P, "colors": C, "tracking_confidence": 1.0}]

    Pm, Cm, fusion_stats = fuse_observations(observations, voxel_size=0.035, min_multiview_voxels=500)
    if len(Pm) < 12:
        return {
            "status": "ok",
            "surface_meshes": [_empty_surface_mesh(0.0, voxel_size)],
            "fusion_stats": fusion_stats,
            "fused_point_count": int(len(Pm)),
        }

    mesh = build_surface_mesh(Pm, Cm, voxel_size=voxel_size)
    confs = [float(o.get("tracking_confidence", 1.0)) for o in observations if "tracking_confidence" in o]
    pose_consistency = analyze_pose_consistency(trajectory, confs)
    return {
        "status": "ok",
        "surface_meshes": [mesh],
        "fused_point_count": int(len(Pm)),
        "fusion_stats": fusion_stats,
        "pose_consistency": pose_consistency,
    }


# ---------------------------------------------------------------------- live endpoint
LIVE = {"session": None}


def process_live_frame(S, payload: dict) -> dict:
    import time

    t0 = time.time()
    bgr = S.decode_base64_image(payload.get("image_base64", ""))
    if bgr is None:
        raise ValueError("Invalid frame image")
    gw, gh = int(payload.get("grid_w", 64)), int(payload.get("grid_h", 48))
    wall = float(payload.get("wall_dist_m", payload.get("range_m", 3.4)))
    hfov = float(payload.get("hfov_deg", HFOV_DEG))
    cam_h = float(payload.get("cam_height_m", CAM_HEIGHT_M))
    pitch_deg = float(payload.get("init_pitch_deg", INIT_PITCH_DEG))
    frame_seq = payload.get("frame_seq")

    sess = LIVE["session"]
    if sess is None or bool(payload.get("reset", False)):
        sess = LIVE["session"] = SlamSession(
            S, z_far=wall, gw=gw, gh=gh, hfov_deg=hfov, cam_height_m=cam_h, init_pitch_deg=pitch_deg
        )

    out = sess.process(bgr, with_points=True)
    latency_ms = int((time.time() - t0) * 1000)
    if out is None:
        return {
            "status": "ok",
            "tracking": False,
            "frame_seq": frame_seq,
            "skipped": sess.skipped,
            "consecutive_skips": sess.consecutive_skips,
            "latency_ms": latency_ms,
            "telemetry": dict(sess.last_telemetry),
        }

    dets = []
    if sess.n % 6 == 1 and bool(payload.get("run_yolo", True)):
        dets = sess.detect(out)

    return {
        "status": "ok",
        "tracking": True,
        "frame_seq": frame_seq,
        "grid_w": sess.gw,
        "grid_h": sess.gh,
        "latency_ms": latency_ms,
        "telemetry": out["telemetry"],
        "pose": {
            "position": [round(float(v), 3) for v in out["pos"]],
            "yaw": round(out["yaw"], 4),
            "pitch": round(out["pitch"], 4),
            "distance_m": round(sess.dist, 3),
        },
        "points_xyz": np.round(out["points"], 3).ravel().tolist(),
        "colors_rgb": out["colors"].ravel().tolist(),
        "detections": dets,
    }


# ---------------------------------------------------------------------- offline endpoint
def process_scan(S, payload: dict) -> dict:
    import time

    t0 = time.time()
    raw = payload.get("frames", [])
    if not raw:
        raise ValueError("No keyframes provided in scan payload.")
    if len(raw) > 80:
        step = len(raw) / 80.0
        raw = [raw[int(i * step)] for i in range(80)]
    n_in = len(raw)

    sess = SlamSession(
        S,
        z_far=float(payload.get("range_m", 3.4)),
        gw=128,
        gh=96,
        hfov_deg=float(payload.get("hfov_deg", HFOV_DEG)),
        cam_height_m=float(payload.get("cam_height_m", CAM_HEIGHT_M)),
        init_pitch_deg=float(payload.get("init_pitch_deg", INIT_PITCH_DEG)),
    )
    observations = []
    frame_confs = []
    raw_dets = []
    yolo_stride = max(1, n_in // 12)
    last_kf_pos = None
    last_kf_yaw = None
    keyframe_fused_count = 0

    for idx, f in enumerate(raw):
        bgr = S.decode_base64_image(f.get("image_base64", ""))
        if bgr is None:
            continue
        out = sess.process(bgr, with_points=True)
        S.update_progress(
            10 + int((idx + 1) / n_in * 82),
            "Building 3D map",
            f"Processing frame {idx + 1} of {n_in}",
            idx + 1, n_in, sum(len(o["points"]) for o in observations),
        )
        if out is None:
            continue

        # Keyframe selection: fuse if first frame, moved >= 0.02m, rotated >= 1.5 deg, or >= 3 frames elapsed
        conf = float(out["telemetry"].get("tracking_confidence", 1.0))
        frame_confs.append(conf)
        pos_now = out["pos"]
        yaw_now = out["yaw"]
        is_kf = (
            last_kf_pos is None
            or (idx % 3 == 0)
            or float(np.linalg.norm(pos_now - last_kf_pos)) >= 0.02
            or abs(yaw_now - last_kf_yaw) >= math.radians(1.5)
        )
        if is_kf and conf >= 0.30 and len(out["points"]) > 0:
            observations.append({
                "frame_id": int(idx),
                "points": out["points"],
                "colors": out["colors"],
                "tracking_confidence": conf,
            })
            last_kf_pos = pos_now.copy()
            last_kf_yaw = yaw_now
            keyframe_fused_count += 1

        if idx % yolo_stride == 0:
            raw_dets.extend(sess.detect(out))

    if sess.n < 3 or not observations:
        raise ValueError(
            "Could not track the camera (too few matching features). Film slowly with good light, "
            "keep textured surfaces in view, and avoid pure blank walls."
        )

    quality_warnings = []
    Pm, Cm, fusion_stats = fuse_observations(observations, voxel_size=0.025, min_multiview_voxels=500, max_points=240000)
    if len(Pm) == 0:
        raise ValueError("Reconstruction produced no valid finite 3D points.")
    if not fusion_stats["multiview_filter_applied"]:
        quality_warnings.append("Low independent multi-view voxel support; single-view points retained.")

    # H-07 fix: skip room regularization on sparse point clouds (< 5000 pts)
    if len(Pm) >= 5000:
        Pm, T = regularize_room(Pm)
        sess.trajectory = [[round(float(v), 3) for v in T(np.array([p]))[0]] for p in sess.trajectory]
        raw_dets = [{**d, **dict(zip(("x", "y", "z"), [float(v) for v in T(np.array([[d["x"], d["y"], d["z"]]]))[0]]))} for d in raw_dets]
        regularization_confidence = "applied"
    else:
        regularization_confidence = "skipped_sparse"
        quality_warnings.append(f"Room regularization skipped ({len(Pm)} points < 5000 threshold).")
    n_pts = len(Pm)

    min_x, max_x = [round(float(np.percentile(Pm[:, 0], q)), 2) for q in (2, 98)]
    min_z, max_z = [round(float(np.percentile(Pm[:, 2], q)), 2) for q in (2, 98)]
    min_y, max_y = [round(float(np.percentile(Pm[:, 1], q)), 2) for q in (2, 98)]
    height_m = round(max_y - min_y, 2) if (max_y - min_y) >= 0.2 else None
    width_m = round(max(0.01, max_x - min_x), 2)
    depth_m = round(max(0.01, max_z - min_z), 2)

    # Angular coverage from actual camera yaw spread (not noisy step vectors)
    if len(sess.yaw_history) >= 2:
        unwrapped_yaws = np.unwrap(np.asarray(sess.yaw_history, dtype=np.float64))
        angular_coverage_deg = round(min(360.0, math.degrees(float(unwrapped_yaws.max() - unwrapped_yaws.min()))), 1)
    else:
        angular_coverage_deg = 0.0

    # Honest tracking rate vs relative scale (never equate tracking rate with metric-scale accuracy)
    total_attempted = max(1, sess.n + sess.skipped)
    tracking_success_rate = round(max(0.0, min(1.0, sess.n / total_attempted)), 3)

    # Spatial occupancy bin density (0.5m x 0.5m XZ bins inside observed bounding box)
    if n_pts > 0:
        bx = np.floor(Pm[:, 0] / 0.5).astype(np.int64)
        bz = np.floor(Pm[:, 2] / 0.5).astype(np.int64)
        occupied_bins = int(len(np.unique(np.column_stack([bx, bz]), axis=0)))
        nx_bins = max(1, int(math.ceil(width_m / 0.5)))
        nz_bins = max(1, int(math.ceil(depth_m / 0.5)))
        total_bbox_bins = nx_bins * nz_bins
        spatial_bin_density_pct = round(min(100.0, 100.0 * occupied_bins / total_bbox_bins), 1)
    else:
        occupied_bins = 0
        total_bbox_bins = 0
        spatial_bin_density_pct = 0.0

    # Cluster detections: need >=2 sightings of the same object, positions averaged
    clusters = []
    for d in sorted(raw_dets, key=lambda d: -d["confidence"]):
        for c in clusters:
            if c["class_name"] == d["class_name"] and math.hypot(c["x"] - d["x"], c["z"] - d["z"]) < 1.0:
                k = c["n"]
                for key in ("x", "y", "z"):
                    c[key] = (c[key] * k + d[key]) / (k + 1)
                c["n"] += 1
                break
        else:
            clusters.append({**d, "n": 1})
    obstacles = []
    pois = [{
        "id": "poi-slam-origin",
        "name": f"Scanned Room ({width_m}m × {depth_m}m)",
        "category": "Room",
        "description": f"{n_pts:,} map points • {sess.dist:.1f} m trajectory",
        "x": round((min_x + max_x) / 2, 2), "y": 0.9, "z": round((min_z + max_z) / 2, 2),
    }]
    for c in clusters:
        if c["n"] < 2:
            continue
        oid = len(obstacles) + 1
        o = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in c.items() if k != "n"}
        o["id"] = f"obs-{oid}"
        obstacles.append(o)
        pois.append({
            "id": f"poi-obs-{oid}", "name": o["label"], "category": o["category"],
            "description": f"Detected in {c['n']} views ({int(o['confidence'] * 100)}% conf)",
            "x": o["x"], "y": round(o["y"] + 0.15, 2), "z": o["z"],
        })

    S.update_progress(95, "Meshing", "Reconstructing 3D surface mesh", n_in, n_in, n_pts)
    surface_mesh = build_surface_mesh(Pm, Cm, voxel_size=0.08)
    pose_consistency = analyze_pose_consistency(sess.trajectory, frame_confs)

    elapsed = round(time.time() - t0, 2)
    S.update_progress(100, "Complete", "3D map ready", n_in, n_in, n_pts)
    last = sess.trajectory[-1] if sess.trajectory else [0, CAM_HEIGHT_M, 0]
    scene_graph = {
        "schema_version": SCHEMA_VERSION,
        "status": "ok",
        "coordinate_system": "right-handed",
        "units": "meters",
        "engine": "Monocular RGB-D SLAM (Essential-matrix VO + affine-locked MiDaS depth + multi-view voxel fusion)",
        "processing_time_sec": elapsed,
        "keyframe_count": n_in,
        "fused_view_count": sess.n,
        "tracking_skipped_frames": sess.skipped,
        "gaussian_splat_count": n_pts,
        "distance_travelled_m": round(sess.dist, 2),
        "trajectory": sess.trajectory,
        "slam_telemetry": {
            "total_map_points": n_pts,
            "distance_travelled_m": round(sess.dist, 2),
            "trajectory": sess.trajectory,
            "final_camera_pose": {
                "position": last,
                "yaw": math.atan2(-(sess.R_w[0, 2]), sess.R_w[2, 2]),
                "pitch": math.asin(float(np.clip(-sess.R_w[1, 2], -1, 1))),
            },
        },
        "room_dimensions": {
            "detected_space_type": "slam_map",
            "width_m": width_m, "depth_m": depth_m, "height_m": height_m,
            "floor_area_m2": round(width_m * depth_m, 1),
            "is_estimate": True,
            "scale_note": "relative_assumed",
            "min_x": min_x, "max_x": max_x, "min_z": min_z, "max_z": max_z,
            "angular_coverage_deg": angular_coverage_deg,
            "coverage_percent": None,
        },
        "camera_config": {
            "hfov_deg": sess.hfov_deg,
            "cam_height_m": sess.cam_height_m,
            "init_pitch_deg": sess.init_pitch_deg,
            "range_m": sess.z_far,
        },
        "quality": {
            "tracking_success_rate": tracking_success_rate,
            "tracking_skipped_frames": sess.skipped,
            "coverage_estimate": None,
            "spatial_bin_density_pct": spatial_bin_density_pct,
            "occupied_spatial_bins": occupied_bins,
            "total_bbox_bins": total_bbox_bins,
            "scale_confidence": None,
            "scale_note": "relative_assumed",
            "depth_confidence": "relative_assumed",  # C-09: MiDaS depth is relative, not independently metric
            "regularization_confidence": regularization_confidence,
            "surface_confidence": surface_mesh["quality"]["confidence"],
            "surface_triangle_count": surface_mesh["triangle_count"],
            "surface_quality": surface_mesh["quality"],
            "observed_coverage": "unknown",
            "fusion_stats": fusion_stats,
            "pose_consistency": pose_consistency,
            "warnings": quality_warnings,
        },
        "gaussian_splats": {
            "count": n_pts,
            "positions": np.round(Pm, 3).ravel().tolist(),
            "colors": np.round(Cm, 3).ravel().tolist(),
            "scales": [0.032] * n_pts,
            "opacities": [0.96] * n_pts,
        },
        "surface_meshes": [surface_mesh],
        "obstacles": obstacles,
        "pois": pois,
    }
    valid, errs = validate_scene_graph(scene_graph)
    if not valid:
        raise ValueError(f"Generated scene graph failed schema validation: {'; '.join(errs)}")
    scene_graph["experimental_spatial_analysis"] = analyze_structure(scene_graph)
    return scene_graph
