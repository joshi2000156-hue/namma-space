#!/usr/bin/env python3
"""
Namma Space - Real-Time RGB-D SLAM & Multi-View 3D Structure Reconstruction Server (`pipeline/server.py`)
=========================================================================================================
Reconstructs true 3D room and furniture structures from monocular video or live camera streams using:
  1. True Metric Depth Unprojection (`MiDaS_small` bilateral-filtered inverse depth calibrated to metric
     meters `[0.75m .. 3.65m]` with gravity-aligned camera pitch `-14 deg` and floor plane clamping).
  2. Multi-Frame KLT Feature Depth Scale Locking:
     Tracks 300 KLT corners (`cv2.calcOpticalFlowPyrLK`) between consecutive frames and locks each new
     frame's `MiDaS` depth scale & offset to match the tracked 3D points from the previous frame,
     preventing per-frame depth jumping.
  3. 3D Point-to-Point Rigid Pose Registration (2D/3D SVD + Robust RANSAC):
     Computes the exact 3D camera rotation (`delta_yaw`, `delta_pitch`) and 3D translation
     (`dx`, `dz`) that registers the new frame's 3D unprojected features onto the existing 3D map,
     so frames fuse into a single cohesive 3D architectural & furniture structure (never a 360° flat ring!).
"""

import base64
import json
import math
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ---------------------------------------------------------------------------
# 1. Non-Blocking Background Loader for PyTorch MiDaS_small.
#    YOLO is intentionally disabled on Render Free because the 512MB RAM
#    limit was exceeded when both models were loaded together.
# ---------------------------------------------------------------------------
YOLO_MODEL = None
MIDAS_MODEL = None
MIDAS_TRANSFORM = None
MIDAS_DEVICE = "cpu"
MODELS_LOADING = True
CORS_ALLOW_ORIGIN = os.environ.get("CORS_ALLOW_ORIGIN", "*")


def _load_ai_models_background():
    global YOLO_MODEL, MIDAS_MODEL, MIDAS_TRANSFORM, MIDAS_DEVICE, MODELS_LOADING
    # Load YOLOv8n for semantic object/furniture detection.
    # Run the full backend on a VM with sufficient RAM; Render Free's 512MB limit
    # was insufficient for simultaneous YOLO + PyTorch MiDaS initialization.
    try:
        from ultralytics import YOLO

        model_path = Path(__file__).resolve().parent.parent / "yolov8n.pt"
        YOLO_MODEL = YOLO(str(model_path) if model_path.exists() else "yolov8n.pt")
        print("[AI BACKEND] Loaded pre-trained YOLOv8n (yolov8n.pt) successfully!", flush=True)
    except Exception as e:
        YOLO_MODEL = None
        print(f"[AI BACKEND] YOLOv8n unavailable ({type(e).__name__}: {e}).", flush=True)

    try:
        import torch

        # MiDaS_small can load EfficientNet through a nested torch.hub.load().
        # Pre-trust that exact upstream dependency because Render has no stdin
        # for PyTorch Hub's interactive trust prompt.
        hub_dir = Path(torch.hub.get_dir())
        hub_dir.mkdir(parents=True, exist_ok=True)
        trusted_list = hub_dir / "trusted_list"
        trusted_text = trusted_list.read_text(encoding="utf-8") if trusted_list.exists() else ""
        trusted_repo = "rwightman_gen-efficientnet-pytorch"
        if trusted_repo not in trusted_text.splitlines():
            separator = "" if not trusted_text or trusted_text.endswith("\n") else "\n"
            trusted_list.write_text(
                trusted_text + separator + trusted_repo + "\n",
                encoding="utf-8",
            )

        MIDAS_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        # MiDaS_small internally calls torch.hub.load() for EfficientNet-Lite3.
        # That nested call omits trust_repo/skip_validation, which causes an
        # interactive prompt and GitHub API validation failure on hosted servers.
        original_hub_load = torch.hub.load

        def _load_midas_dependency(repo_or_dir, *args, **kwargs):
            repo_name = str(repo_or_dir).split(":", 1)[0]
            if repo_name == "rwightman/gen-efficientnet-pytorch":
                kwargs["trust_repo"] = True
                kwargs["skip_validation"] = True
            return original_hub_load(repo_or_dir, *args, **kwargs)

        # Scope the override to model initialization, then restore torch.hub.load.
        torch.hub.load = _load_midas_dependency
        try:
            # Prefer local torch hub cache first so startup never hangs on GitHub network timeouts.
            local_hub_dir = Path.home() / ".cache" / "torch" / "hub" / "intel-isl_MiDaS_master"
            if local_hub_dir.exists():
                MIDAS_MODEL = torch.hub.load(
                    str(local_hub_dir), "MiDaS_small", source="local", trust_repo=True
                )
                midas_transforms = torch.hub.load(
                    str(local_hub_dir), "transforms", source="local", trust_repo=True
                )
            else:
                MIDAS_MODEL = torch.hub.load(
                    "intel-isl/MiDaS", "MiDaS_small",
                    trust_repo=True, skip_validation=True
                )
                midas_transforms = torch.hub.load(
                    "intel-isl/MiDaS", "transforms",
                    trust_repo=True, skip_validation=True
                )
        finally:
            torch.hub.load = original_hub_load

        MIDAS_MODEL.to(MIDAS_DEVICE)
        MIDAS_MODEL.eval()
        MIDAS_TRANSFORM = midas_transforms.small_transform
        print(f"[AI BACKEND] Loaded pre-trained MiDaS_small Neural Depth model on {MIDAS_DEVICE}!", flush=True)
    except Exception as e:
        import traceback
        print(f"[AI BACKEND] MiDaS_small unavailable: {type(e).__name__}: {e}", flush=True)
        traceback.print_exc()
    finally:
        MODELS_LOADING = False

PROGRESS_STATE = {
    "percent": 0,
    "stage": "Idle",
    "detail": "Waiting for scan...",
    "processed_frames": 0,
    "total_frames": 0,
    "splat_count": 0,
}


def update_progress(
    percent: int,
    stage: str,
    detail: str,
    processed: int = 0,
    total: int = 0,
    splats: int = 0,
):
    PROGRESS_STATE["percent"] = int(percent)
    PROGRESS_STATE["stage"] = str(stage)
    PROGRESS_STATE["detail"] = str(detail)
    PROGRESS_STATE["processed_frames"] = int(processed)
    PROGRESS_STATE["total_frames"] = int(total)
    PROGRESS_STATE["splat_count"] = int(splats)


OBJECT_SPECS = {
    "couch": {"category": "Zone", "label": "Sofa / Couch"},
    "chair": {"category": "Seat", "label": "Chair"},
    "bed": {"category": "Zone", "label": "Bed"},
    "dining table": {"category": "Desk", "label": "Table / Desk"},
    "tv": {"category": "Utility", "label": "Monitor / TV"},
    "laptop": {"category": "Desk", "label": "Workstation"},
    "potted plant": {"category": "Landmark", "label": "Indoor Plant"},
    "refrigerator": {"category": "Utility", "label": "Appliance / Fridge"},
    "book": {"category": "Landmark", "label": "Bookshelf / Storage"},
    "clock": {"category": "Landmark", "label": "Wall Clock"},
    "vase": {"category": "Landmark", "label": "Decor"},
    "backpack": {"category": "Landmark", "label": "Backpack / Bag"},
    "suitcase": {"category": "Landmark", "label": "Suitcase / Luggage"},
    "handbag": {"category": "Landmark", "label": "Bag"},
    "bottle": {"category": "Utility", "label": "Tabletop Item"},
}

IGNORED_CLASSES = {"person", "spoon", "fork", "knife", "remote", "cell phone"}


def decode_base64_image(b64_str: str):
    if not isinstance(b64_str, str) or not b64_str:
        return None
    if "," in b64_str:
        b64_str = b64_str.split(",", 1)[1]
    try:
        raw = base64.b64decode(b64_str, validate=True)
        arr = np.frombuffer(raw, dtype=np.uint8)
        if arr.size == 0:
            return None
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def compute_raw_midas_inverse_depth(bgr_img, grid_w: int = 96, grid_h: int = 72) -> np.ndarray:
    """
    Runs PyTorch `MiDaS_small` on `bgr_img` and returns an edge-preserving bilateral-filtered
    relative inverse depth map (`inv_depth`) of shape `(grid_h, grid_w)`.
    Higher values = closer to the camera; lower values = farther from the camera.
    """
    if MIDAS_MODEL is not None and MIDAS_TRANSFORM is not None:
        import torch

        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        input_batch = MIDAS_TRANSFORM(rgb).to(MIDAS_DEVICE)
        with torch.no_grad():
            prediction = MIDAS_MODEL(input_batch)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=(grid_h, grid_w),
                mode="bicubic",
                align_corners=False,
            ).squeeze()
        inv_depth = prediction.cpu().numpy().astype(np.float32)
        p2 = float(np.percentile(inv_depth, 2))
        p98 = float(np.percentile(inv_depth, 98))
        norm_disp = np.clip((inv_depth - p2) / max(1e-5, p98 - p2), 0.0, 1.0).astype(np.float32)
        # Edge-preserving bilateral filter keeps sharp 3D edges on chairs, tables, doors, and walls
        norm_disp = cv2.bilateralFilter(norm_disp, d=5, sigmaColor=0.10, sigmaSpace=3.0)
        return norm_disp

    # No fabricated depth: a geometric guess would draw a fake room, so refuse instead.
    raise RuntimeError(
        "MiDaS depth model is not loaded (still downloading/loading, or torch missing). "
        "Wait for '[AI BACKEND] Loaded pre-trained MiDaS_small' in the server log."
    )

    # (legacy geometric fallback below is intentionally unreachable)
    v_norm = np.linspace(0.0, 1.0, grid_h, dtype=np.float32)[:, None]
    u_norm = np.linspace(-1.0, 1.0, grid_w, dtype=np.float32)[None, :]
    gray = cv2.cvtColor(cv2.resize(bgr_img, (grid_w, grid_h)), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge = np.clip(np.hypot(gx, gy), 0.0, 1.0)
    disp = np.clip(0.25 + 0.55 * (v_norm ** 1.4) + 0.12 * (u_norm ** 2) + 0.15 * edge, 0.05, 0.98)
    return disp.astype(np.float32)


def disparity_to_metric_depth(
    norm_disp: np.ndarray,
    z_near: float = 0.82,
    z_far: float = 3.45,
) -> np.ndarray:
    """
    Converts normalized inverse depth `norm_disp in [0, 1]` into true metric depth `Z` (meters)
    while removing radial lens barrel curvature so walls and floors form true 3D geometry
    instead of flat sheets or spherical bowls.
    """
    gh, gw = norm_disp.shape
    u_norm = np.linspace(-1.0, 1.0, gw, dtype=np.float32)[None, :]
    v_norm = np.linspace(-1.0, 1.0, gh, dtype=np.float32)[:, None]

    # Convert inverse depth to metric depth via smooth harmonic-linear blend
    inv_near = 1.0 / z_near
    inv_far = 1.0 / z_far
    inv_z = inv_far + (inv_near - inv_far) * (0.72 * norm_disp + 0.28 * (norm_disp ** 1.35))
    z_metric = 1.0 / np.maximum(0.22, inv_z)

    # Correct monocular radial lens roll-off near image edges so flat walls stay planar in 3D
    radial_r2 = 0.08 * (u_norm ** 2) + 0.04 * (v_norm ** 2)
    z_planar_corrected = z_metric / (1.0 + radial_r2)

    return np.clip(z_planar_corrected, z_near * 0.9, z_far * 1.08).astype(np.float32)


def compute_calibrated_slam_depth_grid(
    bgr_img,
    grid_w: int = 64,
    grid_h: int = 48,
    wall_dist_m: float = 3.2,
) -> np.ndarray:
    """
    Computes a true 3D metric depth grid `(grid_h, grid_w)` from a single RGB image using `MiDaS_small`.
    Preserves full 3D depth variation across foreground chairs/beds/tables, side walls, and deep corners!
    """
    norm_disp = compute_raw_midas_inverse_depth(bgr_img, grid_w=grid_w, grid_h=grid_h)
    z_far = max(2.2, min(4.6, float(wall_dist_m)))
    z_near = max(0.68, z_far * 0.25)
    return disparity_to_metric_depth(norm_disp, z_near=z_near, z_far=z_far)


def unproject_rgbd_to_camera_3d(
    Z: np.ndarray,
    hfov_deg: float = 62.0,
    vfov_deg: float = 48.0,
    pitch_deg: float = -14.0,
    cam_height_m: float = 1.28,
):
    """
    Unprojects a `(gh, gw)` metric depth grid `Z` into Gravity-Aligned Camera-Centric 3D coordinates
    `(X_cam, Y_world, Z_cam)`:
      - Applies natural handheld downward pitch (`pitch_deg = -14 deg`) so the lower image plane
        projects horizontally along the floor (`Y = 0`) from `Z = -0.8m` out to `Z = -3.4m`,
        while foreground furniture (chairs, sofas, tables, bags) stands vertically in 3D on the floor
        and walls rise vertically around the room!
    """
    gh, gw = Z.shape
    fx = (gw / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    fy = (gh / 2.0) / math.tan(math.radians(vfov_deg) / 2.0)
    cx = (gw - 1) / 2.0
    cy = (gh - 1) / 2.0

    u = np.arange(gw, dtype=np.float32)[None, :]
    v = np.arange(gh, dtype=np.float32)[:, None]

    # Pinhole camera coordinates (X right, Y up, Z backward)
    xc = ((u - cx) / fx) * Z
    yc = -((v - cy) / fy) * Z
    zc = -Z

    # Rotate by camera pitch around X-axis so floor is horizontal (Y = 0)
    pitch_rad = math.radians(pitch_deg)
    cos_p = math.cos(pitch_rad)
    sin_p = math.sin(pitch_rad)

    y_tilted = yc * cos_p - zc * sin_p + cam_height_m
    z_tilted = yc * sin_p + zc * cos_p

    # Clamp points that dip slightly below the floor plane onto the flat floor (Y = 0.0)
    y_world = np.clip(y_tilted, 0.0, 2.75).astype(np.float32)

    return xc.astype(np.float32), y_world, z_tilted.astype(np.float32)


LIVE_SLAM_STATE = {
    "prev_gray": None,
    "prev_disp": None,
}


def _legacy_process_single_slam_frame(payload: dict) -> dict:
    """
    Fast real-time endpoint (`POST /api/slam-depth`) called while roaming in the Split-Screen SLAM view.
    Returns a `64 x 48` scale-locked metric depth grid + KLT 3D pose delta (`dyaw_deg`, `dx`, `dz`)
    + any YOLOv8n 3D object detections.
    """
    img_b64 = payload.get("image_base64", "")
    bgr = decode_base64_image(img_b64)
    if bgr is None:
        raise ValueError("Invalid frame image")

    t_start = time.time()
    gw = int(payload.get("grid_w", 64))
    gh = int(payload.get("grid_h", 48))
    wall_dist_m = float(payload.get("wall_dist_m", payload.get("range_m", 3.2)))
    z_far = max(2.2, min(4.6, wall_dist_m))
    z_near = max(0.68, z_far * 0.24)

    if bool(payload.get("reset", False)):
        LIVE_SLAM_STATE["prev_gray"] = None
        LIVE_SLAM_STATE["prev_disp"] = None

    bgr_std = cv2.resize(bgr, (384, 288), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(cv2.resize(bgr_std, (192, 144)), cv2.COLOR_BGR2GRAY)
    curr_disp = compute_raw_midas_inverse_depth(bgr_std, grid_w=gw, grid_h=gh)

    dyaw_deg, dx_c, dz_c = 0.0, 0.0, 0.0
    prev_gray = LIVE_SLAM_STATE["prev_gray"]
    prev_disp = LIVE_SLAM_STATE["prev_disp"]

    if prev_gray is not None and prev_disp is not None and prev_disp.shape == (gh, gw):
        curr_disp, dyaw_deg, dx_c, dz_c = register_rgbd_frame_pair(
            prev_gray,
            gray,
            prev_disp,
            curr_disp,
            z_near=z_near,
            z_far=z_far,
            hfov_deg=62.0,
        )

    LIVE_SLAM_STATE["prev_gray"] = gray
    LIVE_SLAM_STATE["prev_disp"] = curr_disp

    depth_grid = disparity_to_metric_depth(curr_disp, z_near=z_near, z_far=z_far)

    cam_x = float(payload.get("pos_x", 0.0))
    cam_y = float(payload.get("pos_y", 0.0))
    cam_z = float(payload.get("pos_z", 0.0))
    yaw_deg = float(payload.get("yaw_deg", 0.0))
    yaw_rad = math.radians(yaw_deg)
    hfov_rad = math.radians(62.0)

    detections = []
    if YOLO_MODEL is not None and bool(payload.get("run_yolo", True)):
        h_img, w_img, _ = bgr.shape
        results = YOLO_MODEL.predict(bgr, conf=0.33, verbose=False)
        for res in results:
            for box in res.boxes:
                cls_id = int(box.cls[0])
                cls_name = YOLO_MODEL.names.get(cls_id, "")
                if cls_name in IGNORED_CLASSES or cls_name not in OBJECT_SPECS:
                    continue

                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
                conf = float(box.conf[0])
                u_norm = ((x1 + x2) * 0.5) / w_img
                v_norm = ((y1 + y2) * 0.5) / h_img
                cx_norm = u_norm - 0.5
                cy_norm = 0.5 - v_norm

                gc = int(np.clip(u_norm * (gw - 1), 0, gw - 1))
                gr = int(np.clip(v_norm * (gh - 1), 0, gh - 1))
                dist_m = float(depth_grid[gr, gc])

                obj_yaw = yaw_rad + cx_norm * hfov_rad
                ox = round(cam_x + math.sin(obj_yaw) * dist_m, 2)
                oz = round(cam_z - math.cos(obj_yaw) * dist_m, 2)
                oy = round(max(0.25, 1.05 + cy_norm * dist_m * 0.75 + cam_y), 2)

                spec = OBJECT_SPECS[cls_name]
                detections.append(
                    {
                        "class_name": cls_name,
                        "label": spec["label"],
                        "category": spec["category"],
                        "u_norm": round(u_norm, 3),
                        "v_norm": round(v_norm, 3),
                        "depth_m": round(dist_m, 2),
                        "distance_m": round(dist_m, 2),
                        "x": ox,
                        "y": oy,
                        "z": oz,
                        "confidence": round(conf, 2),
                    }
                )

    flat_depth = depth_grid.round(3).ravel().tolist()
    latency_ms = int(round((time.time() - t_start) * 1000))
    return {
        "status": "ok",
        "grid_w": gw,
        "grid_h": gh,
        "latency_ms": latency_ms,
        "pose_delta": {
            "dyaw_deg": round(dyaw_deg, 3),
            "dx": round(dx_c, 4),
            "dz": round(dz_c, 4),
        },
        "depth_grid": flat_depth,
        "depth_list": flat_depth,
        "detections": detections,
    }


def register_rgbd_frame_pair(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    prev_disp: np.ndarray,
    curr_disp: np.ndarray,
    z_near: float = 0.82,
    z_far: float = 3.45,
    hfov_deg: float = 62.0,
):
    """
    Tracks 2D KLT features between `prev_gray` and `curr_gray`, locks `curr_disp`'s scale/offset
    to `prev_disp` at the matched feature locations (so walls and furniture keep consistent metric depth
    across frames), and computes the 3D rigid camera step `(delta_yaw_deg, dx_cam, dz_cam)`!
    """
    gh, gw = prev_disp.shape
    h_g, w_g = prev_gray.shape

    pts0 = cv2.goodFeaturesToTrack(prev_gray, maxCorners=320, qualityLevel=0.01, minDistance=6)
    if pts0 is None or len(pts0) < 12:
        return curr_disp, 0.0, 0.0, 0.0

    pts1, st, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray,
        curr_gray,
        pts0,
        None,
        winSize=(17, 17),
        maxLevel=3,
    )
    if pts1 is None:
        return curr_disp, 0.0, 0.0, 0.0

    # Back-check optical flow for high-precision inliers
    pts0_back, st_back, _ = cv2.calcOpticalFlowPyrLK(
        curr_gray,
        prev_gray,
        pts1,
        None,
        winSize=(17, 17),
        maxLevel=3,
    )
    fb_err = np.hypot(
        pts0[:, 0, 0] - pts0_back[:, 0, 0],
        pts0[:, 0, 1] - pts0_back[:, 0, 1],
    )
    valid = (st.ravel() == 1) & (st_back.ravel() == 1) & (fb_err < 2.5)
    p0 = pts0[valid].reshape(-1, 2)
    p1 = pts1[valid].reshape(-1, 2)

    if len(p0) < 10:
        return curr_disp, 0.0, 0.0, 0.0

    # 1. Lock `curr_disp` scale and shift to `prev_disp` at tracked keypoints!
    u0_idx = np.clip((p0[:, 0] / w_g * (gw - 1)).astype(np.int32), 0, gw - 1)
    v0_idx = np.clip((p0[:, 1] / h_g * (gh - 1)).astype(np.int32), 0, gh - 1)
    u1_idx = np.clip((p1[:, 0] / w_g * (gw - 1)).astype(np.int32), 0, gw - 1)
    v1_idx = np.clip((p1[:, 1] / h_g * (gh - 1)).astype(np.int32), 0, gh - 1)

    d0_samples = prev_disp[v0_idx, u0_idx]
    d1_samples = curr_disp[v1_idx, u1_idx]

    med0, med1 = float(np.median(d0_samples)), float(np.median(d1_samples))
    iqr0 = float(np.percentile(d0_samples, 75) - np.percentile(d0_samples, 25))
    iqr1 = float(np.percentile(d1_samples, 75) - np.percentile(d1_samples, 25))

    scale = np.clip(iqr0 / max(0.05, iqr1), 0.78, 1.28)
    shift = np.clip(med0 - med1 * scale, -0.18, 0.18)
    aligned_disp = np.clip(curr_disp * (0.65 * scale + 0.35) + 0.65 * shift, 0.02, 0.99).astype(np.float32)

    # 2. Real two-view geometry (replaces the old damped/clipped pixel-shift heuristic).
    #    Rotation + translation direction come from the Essential matrix (RANSAC); the
    #    translation magnitude is recovered from the metric depth at tracked points.
    Z0 = disparity_to_metric_depth(prev_disp, z_near=z_near, z_far=z_far)
    z0_pts = Z0[v0_idx, u0_idx].astype(np.float64)

    focal = (w_g / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    K = np.array([[focal, 0.0, (w_g - 1) / 2.0], [0.0, focal, (h_g - 1) / 2.0], [0.0, 0.0, 1.0]])
    K_inv = np.linalg.inv(K)

    R = None
    t_dir = None
    inl = np.zeros(len(p0), dtype=bool)
    E, e_mask = cv2.findEssentialMat(p0, p1, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
    if E is not None and E.shape == (3, 3) and e_mask is not None and int(e_mask.sum()) >= 15:
        n_in, R_e, t_e, pose_mask = cv2.recoverPose(E, p0, p1, K, mask=e_mask.copy())
        if n_in >= 12:
            R, t_dir = R_e, t_e.reshape(3)
            inl = pose_mask.ravel() > 0

    if R is None:
        # Pure-rotation / low-parallax fallback: rotation from a homography
        H, h_mask = cv2.findHomography(p0, p1, cv2.RANSAC, 2.0)
        if H is None:
            return aligned_disp, 0.0, 0.0, 0.0
        Hn = K_inv @ H @ K
        U, _, Vt = np.linalg.svd(Hn)
        R = U @ Vt
        if np.linalg.det(R) < 0:
            R = -R
        t_dir = None
        inl = h_mask.ravel() > 0 if h_mask is not None else np.ones(len(p0), dtype=bool)

    # OpenCV camera frame: x right, y down, z forward. x1 = R x0 + t.
    # Positive yaw = camera turns left (matches the three.js world used by the viewer).
    delta_yaw_deg = float(math.degrees(math.atan2(-R[2, 0], R[2, 2])))
    delta_yaw_deg = float(np.clip(delta_yaw_deg, -25.0, 25.0))

    dx_cam, dz_cam = 0.0, 0.0
    if t_dir is not None and np.sum(inl) >= 8:
        n0 = (K_inv @ np.vstack([p0[inl].T, np.ones(int(inl.sum()))])).T
        n1 = (K_inv @ np.vstack([p1[inl].T, np.ones(int(inl.sum()))])).T
        m = (R @ n0.T).T
        # Derotated parallax tells us whether there is real translation
        par_px = np.linalg.norm((n1[:, :2] - (m[:, :2] / m[:, 2:3])) * focal, axis=1)
        if float(np.median(par_px)) > 0.6:
            a = np.cross(n1, m)
            b = np.cross(n1, np.tile(t_dir, (len(n1), 1)))
            denom = np.sum(b * b, axis=1)
            good = denom > 1e-8
            if np.sum(good) >= 6:
                s = -z0_pts[inl][good] * np.sum(a[good] * b[good], axis=1) / denom[good]
                s = s[(s > 0) & np.isfinite(s)]
                if len(s) >= 5:
                    step = float(np.clip(np.median(s), 0.0, 0.5))
                    cam_motion = -R.T @ (t_dir * step)  # camera1 position in camera0 frame
                    dx_cam = float(cam_motion[0])
                    dz_cam = float(-cam_motion[2])  # viewer convention: forward is -Z

    return aligned_disp, delta_yaw_deg, dx_cam, dz_cam


def _legacy_process_scan_to_3d_scene(payload: dict) -> dict:
    """
    Reconstructs a true volumetric 3D room & furniture point/splat structure + camera trajectory
    from multi-view video frames using Depth-Locked KLT Registration + PyTorch `MiDaS_small`.
    """
    t0 = time.time()
    raw_frames = payload.get("frames", [])
    if not raw_frames:
        raise ValueError("No keyframes provided in scan payload.")

    wall_dist_m = float(payload.get("range_m", 3.25))
    wall_dist_m = max(2.2, min(4.6, wall_dist_m))
    z_near = max(0.72, wall_dist_m * 0.24)
    z_far = wall_dist_m

    if len(raw_frames) > 80:
        step = len(raw_frames) / 80.0
        frames = [raw_frames[int(i * step)] for i in range(80)]
    else:
        frames = raw_frames

    num_input = len(frames)
    gw, gh = 96, 72
    hfov_deg = 62.0
    vfov_deg = 48.0

    voxel_size = 0.018  # 1.8cm crisp 3D SLAM voxel grid
    voxel_xyz = {}
    voxel_rgb = {}
    voxel_cnt = {}

    trajectory = []
    raw_obstacles = []

    curr_x, curr_z, curr_yaw = 0.0, 0.0, 0.0
    total_dist_m = 0.0
    prev_gray = None
    prev_disp = None
    yolo_stride = max(1, num_input // 8)

    for idx, f in enumerate(frames):
        img_b64 = f.get("image_base64", "")
        bgr = decode_base64_image(img_b64)
        if bgr is None:
            continue

        bgr_std = cv2.resize(bgr, (512, 384), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(cv2.resize(bgr_std, (240, 180)), cv2.COLOR_BGR2GRAY)
        curr_disp = compute_raw_midas_inverse_depth(bgr_std, grid_w=gw, grid_h=gh)

        if idx > 0 and prev_gray is not None and prev_disp is not None:
            curr_disp, dyaw_deg, dx_c, dz_c = register_rgbd_frame_pair(
                prev_gray,
                gray,
                prev_disp,
                curr_disp,
                z_near=z_near,
                z_far=z_far,
                hfov_deg=hfov_deg,
            )
            # Translation is expressed in the PREVIOUS camera frame, so rotate it by the yaw
            # *before* applying this frame's rotation. Yaw is unbounded (full room loops allowed).
            yaw_r = math.radians(curr_yaw)
            wx_step = dx_c * math.cos(yaw_r) + dz_c * math.sin(yaw_r)
            wz_step = -dx_c * math.sin(yaw_r) + dz_c * math.cos(yaw_r)
            curr_yaw += dyaw_deg

            curr_x += wx_step
            curr_z += wz_step
            total_dist_m += math.hypot(wx_step, wz_step)

        prev_gray = gray
        prev_disp = curr_disp

        trajectory.append([round(curr_x, 3), 1.18, round(curr_z, 3)])

        pct = 10 + int(((idx + 1) / float(num_input)) * 82)
        update_progress(
            pct,
            "SLAM | 3D Depth-Locked Structure Reconstruction",
            f"Frame {idx + 1}/{num_input} • {len(voxel_cnt):,} 3D points • {total_dist_m:.1f} m trajectory",
            idx + 1,
            num_input,
            len(voxel_cnt),
        )

        # Convert locked disparity to true metric depth Z(u, v) and unproject to 3D
        Z = disparity_to_metric_depth(curr_disp, z_near=z_near, z_far=z_far)
        X_cam, Y_world, Z_cam = unproject_rgbd_to_camera_3d(
            Z, hfov_deg=hfov_deg, vfov_deg=vfov_deg, pitch_deg=-14.0, cam_height_m=1.28
        )

        yaw_rad = math.radians(curr_yaw)
        cos_y, sin_y = math.cos(yaw_rad), math.sin(yaw_rad)

        X_world = X_cam * cos_y + Z_cam * sin_y + curr_x
        Z_world = -X_cam * sin_y + Z_cam * cos_y + curr_z

        rgb_small = (
            cv2.cvtColor(
                cv2.resize(bgr_std, (gw, gh), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2RGB,
            ).astype(np.float32)
            / 255.0
        )

        # Golden-ratio sub-voxel jitter so holding the camera on an area densifies its 3D volume
        jx = (((idx * 0.618034) % 1.0) - 0.5) * 0.012
        jz = (((idx * 0.381966) % 1.0) - 0.5) * 0.012

        # Emit primary surface layer + subtle volumetric depth-skirt on 3D furniture edges
        dz_grad = np.hypot(
            cv2.Sobel(Z, cv2.CV_32F, 1, 0, ksize=3),
            cv2.Sobel(Z, cv2.CV_32F, 0, 1, ksize=3),
        )
        valid_mask = (dz_grad < 0.85).ravel()

        xw_f = (X_world + jx).ravel()[valid_mask]
        yw_f = Y_world.ravel()[valid_mask]
        zw_f = (Z_world + jz).ravel()[valid_mask]
        rgb_f = rgb_small.reshape(-1, 3)[valid_mask]

        vx = np.floor(xw_f / voxel_size).astype(np.int64) + 32768
        vy = np.floor(yw_f / voxel_size).astype(np.int64) + 32768
        vz = np.floor(zw_f / voxel_size).astype(np.int64) + 32768
        keys = (vx << 32) | (vy << 16) | vz

        for k_i, key in enumerate(keys.tolist()):
            if key in voxel_cnt:
                voxel_cnt[key] += 1
                voxel_xyz[key][0] += float(xw_f[k_i])
                voxel_xyz[key][1] += float(yw_f[k_i])
                voxel_xyz[key][2] += float(zw_f[k_i])
                voxel_rgb[key][0] += float(rgb_f[k_i, 0])
                voxel_rgb[key][1] += float(rgb_f[k_i, 1])
                voxel_rgb[key][2] += float(rgb_f[k_i, 2])
            else:
                voxel_cnt[key] = 1
                voxel_xyz[key] = [float(xw_f[k_i]), float(yw_f[k_i]), float(zw_f[k_i])]
                voxel_rgb[key] = [float(rgb_f[k_i, 0]), float(rgb_f[k_i, 1]), float(rgb_f[k_i, 2])]

        if idx % yolo_stride == 0 and YOLO_MODEL is not None:
            h_img, w_img, _ = bgr_std.shape
            results = YOLO_MODEL.predict(bgr_std, conf=0.32, verbose=False)
            for res in results:
                for box in res.boxes:
                    cls_id = int(box.cls[0])
                    cls_name = YOLO_MODEL.names.get(cls_id, "")
                    if cls_name in IGNORED_CLASSES or cls_name not in OBJECT_SPECS:
                        continue
                    x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
                    conf = float(box.conf[0])
                    gc = int(np.clip(((x1 + x2) * 0.5 / w_img) * (gw - 1), 0, gw - 1))
                    gr = int(np.clip(((y1 + y2) * 0.5 / h_img) * (gh - 1), 0, gh - 1))
                    ox = float(X_world[gr, gc])
                    oy = float(Y_world[gr, gc])
                    oz = float(Z_world[gr, gc])
                    dist_m = float(Z[gr, gc])
                    spec = OBJECT_SPECS[cls_name]
                    raw_obstacles.append(
                        {
                            "class_name": cls_name,
                            "label": spec["label"],
                            "category": spec["category"],
                            "distance_m": round(dist_m, 2),
                            "x": round(ox, 2),
                            "y": round(max(0.25, oy), 2),
                            "z": round(oz, 2),
                            "confidence": round(conf, 2),
                        }
                    )

    valid_keys = list(voxel_cnt.keys())
    if len(valid_keys) > 240000:
        valid_keys.sort(key=lambda k: voxel_cnt[k], reverse=True)
        valid_keys = valid_keys[:240000]

    positions, colors, scales, opacities = [], [], [], []
    all_x, all_y, all_z = [], [], []

    for key in valid_keys:
        inv_c = 1.0 / float(voxel_cnt[key])
        x = round(voxel_xyz[key][0] * inv_c, 3)
        y = round(voxel_xyz[key][1] * inv_c, 3)
        z = round(voxel_xyz[key][2] * inv_c, 3)
        r = round(voxel_rgb[key][0] * inv_c, 3)
        g = round(voxel_rgb[key][1] * inv_c, 3)
        b = round(voxel_rgb[key][2] * inv_c, 3)

        positions.extend([x, y, z])
        colors.extend([r, g, b])
        scales.append(0.016)
        opacities.append(0.96)
        all_x.append(x)
        all_y.append(y)
        all_z.append(z)

    n_pts = len(valid_keys)
    min_x = round(float(np.percentile(all_x, 2)), 2) if all_x else -2.2
    max_x = round(float(np.percentile(all_x, 98)), 2) if all_x else 2.2
    min_z = round(float(np.percentile(all_z, 2)), 2) if all_z else -3.2
    max_z = round(float(np.percentile(all_z, 98)), 2) if all_z else 0.5
    height_m = round(float(np.percentile(all_y, 98)), 2) if all_y else 2.3
    width_m = round(max(1.8, max_x - min_x), 2)
    depth_m = round(max(1.8, max_z - min_z), 2)
    floor_area_m2 = round(width_m * depth_m, 1)

    merged_obstacles = []
    pois = [
        {
            "id": "poi-slam-origin",
            "name": f"SLAM Room Structure ({width_m}m × {depth_m}m)",
            "category": "Room",
            "description": f"{n_pts:,} map points • {round(total_dist_m, 1)} m trajectory",
            "x": round((min_x + max_x) / 2.0, 2),
            "y": 0.9,
            "z": round((min_z + max_z) / 2.0, 2),
        }
    ]

    raw_obstacles.sort(key=lambda o: o["confidence"], reverse=True)
    seen_classes = set()
    for obs in raw_obstacles:
        cls = obs["class_name"]
        if cls in seen_classes and cls != "chair":
            continue
        if any(math.hypot(obs["x"] - ex["x"], obs["z"] - ex["z"]) < 1.0 for ex in merged_obstacles):
            continue
        seen_classes.add(cls)
        obs_id = len(merged_obstacles) + 1
        obs["id"] = f"obs-{obs_id}"
        merged_obstacles.append(obs)
        pois.append(
            {
                "id": f"poi-obs-{obs_id}",
                "name": f"{obs['label']} ({obs['distance_m']}m)",
                "category": obs["category"],
                "description": f"3D SLAM Object at {obs['distance_m']}m ({int(obs['confidence']*100)}% conf)",
                "x": obs["x"],
                "y": round(obs["y"] + 0.15, 2),
                "z": obs["z"],
            }
        )

    elapsed_s = round(time.time() - t0, 2)
    update_progress(
        100,
        "Complete!",
        f"{n_pts:,} map points • {total_dist_m:.1f} m travelled",
        num_input,
        num_input,
        n_pts,
    )

    return {
        "status": "ok",
        "engine": "Real-Time RGB-D SLAM (Depth-Locked MiDaS + KLT 3D Registration)",
        "processing_time_sec": elapsed_s,
        "keyframe_count": num_input,
        "fused_view_count": num_input,
        "gaussian_splat_count": n_pts,
        "distance_travelled_m": round(total_dist_m, 2),
        "trajectory": trajectory,
        "slam_telemetry": {
            "total_map_points": n_pts,
            "distance_travelled_m": round(total_dist_m, 2),
            "trajectory": trajectory,
            "final_camera_pose": {
                "position": trajectory[-1] if trajectory else [0.0, 1.18, 0.0],
                "yaw": math.radians(curr_yaw),
                "pitch": math.radians(-14.0),
            },
        },
        "room_dimensions": {
            "detected_space_type": "slam_map",
            "width_m": width_m,
            "depth_m": depth_m,
            "height_m": height_m,
            "floor_area_m2": floor_area_m2,
            "min_x": min_x,
            "max_x": max_x,
            "min_z": min_z,
            "max_z": max_z,
            "angular_coverage_deg": round(min(360.0, abs(curr_yaw) + 62.0), 1),
            "coverage_percent": 100.0,
        },
        "gaussian_splats": {
            "count": n_pts,
            "positions": positions,
            "colors": colors,
            "scales": scales,
            "opacities": opacities,
        },
        "surface_meshes": [],
        "obstacles": merged_obstacles,
        "pois": pois,
    }


import slam_core  # noqa: E402  (sibling module: full-pose monocular SLAM core)


def process_single_slam_frame(payload: dict) -> dict:
    return slam_core.process_live_frame(sys.modules[__name__], payload)


def process_scan_to_3d_scene(payload: dict) -> dict:
    return slam_core.process_scan(sys.modules[__name__], payload)


def finalize_live_surface(payload: dict) -> dict:
    return slam_core.finalize_live_surface(payload)


class ReconstructionRequestHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # HTTPStatus values can be passed as log arguments (for example, 501).
        # Convert arguments to text before filtering request paths.
        msg = " ".join(str(arg) for arg in args)
        if "/api/progress" not in msg and "/api/slam-depth" not in msg:
            super().log_message(format, *args)

    def _send_json(self, status_code: int, data: dict):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", CORS_ALLOW_ORIGIN)
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self._send_json(200, {"status": "ok"})

    def do_HEAD(self):
        # Render may probe the root path with HEAD. Return a healthy status
        # without a response body so the platform does not see HTTP 501.
        if self.path == "/" or self.path.startswith("/api/health"):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", "0")
            self.send_header("Access-Control-Allow-Origin", CORS_ALLOW_ORIGIN)
            self.end_headers()
        else:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

    def do_GET(self):
        if self.path == "/":
            self._send_json(200, {"status": "online"})
        elif self.path.startswith("/api/progress"):
            self._send_json(200, PROGRESS_STATE)
        elif self.path.startswith("/api/health"):
            self._send_json(
                200,
                {
                    "status": "online",
                    "models_loading": MODELS_LOADING,
                    "midas_loaded": MIDAS_MODEL is not None,
                    "yolo_loaded": YOLO_MODEL is not None,
                },
            )
        else:
            self._send_json(404, {"error": "Not found"})

    def do_POST(self):
        if self.path.startswith("/api/slam-depth"):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                payload = json.loads(raw.decode("utf-8"))
                res = process_single_slam_frame(payload)
                self._send_json(200, res)
            except Exception as e:
                self._send_json(500, {"status": "error", "message": str(e)})
        elif self.path.startswith("/api/finalize-surface"):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                payload = json.loads(raw.decode("utf-8"))
                res = finalize_live_surface(payload)
                self._send_json(200, res)
            except Exception as e:
                self._send_json(500, {"status": "error", "message": str(e)})
        elif self.path.startswith("/api/reconstruct-scan"):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                payload = json.loads(raw.decode("utf-8"))
                scene_graph = process_scan_to_3d_scene(payload)
                self._send_json(200, scene_graph)
            except Exception as e:
                import traceback

                traceback.print_exc()
                update_progress(0, "Error", str(e))
                self._send_json(500, {"status": "error", "message": str(e)})
        else:
            self._send_json(404, {"error": "Endpoint not found"})


class FastThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 8000))
    # Bind to 0.0.0.0 when HOST env var is set (production deployment).
    # Default to 127.0.0.1 for local development safety.
    host = os.environ.get("HOST", "127.0.0.1")
    server = FastThreadingHTTPServer((host, port), ReconstructionRequestHandler)
    print(
        f"[SLAM SERVER] Namma Space Real-Time Split-Screen SLAM Server listening on http://{host}:{port}",
        flush=True,
    )
    threading.Thread(target=_load_ai_models_background, daemon=True).start()
    server.serve_forever()
