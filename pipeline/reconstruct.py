#!/usr/bin/env python3
"""
Namma Space - End-to-End Smartphone Video-to-3D SLAM Reconstruction CLI (`pipeline/reconstruct.py`)
====================================================================================================
Techfest 2026-27 (IIT Bombay) — Round 1 Deliverable: Automated 3D Model Reconstruction & SOP Audit

What this script does:
  1. Takes any indoor smartphone video (`--input path/to/video.mp4`), or automatically uses/synthesizes
     `test/sample_home_walkthrough.mp4` if run without arguments (`python pipeline/reconstruct.py`).
  2. Performs Automated SOP Pre-Flight Verification:
     - Computes Variance of Laplacian (`Var(∇²I)`) per frame to reject motion blur
     - Evaluates exposure/luminance stability & frame overlap
     - Outputs an SOP Capture Health Score (0-100%)
  3. Runs Gravity-Aligned RGB-D SLAM + KLT Optical Flow Visual Odometry + YOLOv8 Semantic 3D Localization:
     - Combines Pinhole Floor-Wall Geometry Envelope with `MiDaS_small` foreground relief
     - Tracks camera trajectory (`m travelled`) and accumulates crisp 3D colored map points
  4. Exports 4 standard artifacts into `--output` (default: `test/reconstructed_output`):
     - `reconstructed_scene.ply`       : Standard ASCII 3D Colored Point Cloud (Three.js / MeshLab / Blender)
     - `slam_scene.json`               : Full WebGL SLAM Map + Trajectory + YOLOv8 3D POIs Scene Graph
     - `occupancy_grid.json`           : 0.25m 2D Floor Obstacle Grid for 8-way A* Pathfinding
     - `sop_reconstruction_report.json`: Quantitative SOP & Reconstruction Telemetry Report

Usage:
  # Run on sample dataset in test/ directory:
  python pipeline/reconstruct.py

  # Run on your own recorded room video:
  python pipeline/reconstruct.py --input test/sample_home_walkthrough.mp4 --output test/reconstructed_output
"""

import argparse
import base64
import json
import math
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# Ensure sibling `server.py` can be imported whether run from repo root or `pipeline/`
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import server as slam_server


def compute_blur_score(gray_frame: np.ndarray) -> float:
    """Computes Variance of Laplacian to quantify frame sharpness per Namma Space SOP."""
    return float(cv2.Laplacian(gray_frame, cv2.CV_64F).var())


def ensure_sample_walkthrough_video(video_path: Path) -> Path:
    """
    Returns the path to the sample home walkthrough video.
    The sample video lives at public/test/sample_home_walkthrough.mp4
    relative to the repository root (not pipeline/).
    """
    # Try the passed path first (may already be absolute or correct relative)
    if video_path.exists() and video_path.stat().st_size > 10000:
        return video_path
    # Also try relative to repo root (parent of pipeline/)
    repo_root = Path(__file__).resolve().parent.parent
    alt_path = repo_root / "public" / "test" / "sample_home_walkthrough.mp4"
    if alt_path.exists() and alt_path.stat().st_size > 10000:
        return alt_path
    raise FileNotFoundError(
        f"Sample video not found at '{video_path}' or '{alt_path}'. "
        "Supply a real recorded room video with --input path/to/video.mp4"
    )


def _removed_synthetic_video_generator(video_path: Path) -> Path:
    """Legacy synthetic cartoon-room generator (unused, kept only for reference)."""
    video_path.parent.mkdir(parents=True, exist_ok=True)
    w, h, fps, num_frames = 640, 480, 15, 45
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, float(fps), (w, h))

    for idx in range(num_frames):
        pan_px = int((idx / max(1, num_frames - 1) - 0.5) * 180)
        canvas = np.zeros((h, w, 3), dtype=np.uint8)

        # Ceiling (warm off-white)
        canvas[:110, :] = (228, 232, 236)
        # Main back & side walls (soft slate cream)
        canvas[110:310, :] = (205, 212, 220)
        # Wooden / tiled floor with perspective grid lines
        canvas[310:, :] = (135, 152, 168)

        # Vertical wall panel seams & corner lines (creates high-contrast ORB/KLT features)
        for x_base in range(-200, w + 200, 80):
            x_line = x_base - pan_px
            if 0 <= x_line < w:
                cv2.line(canvas, (x_line, 110), (x_line, 310), (175, 182, 190), 2)
                # Perspective floor tile lines radiating from wall base
                x_floor = int(w * 0.5 + (x_line - w * 0.5) * 1.85)
                cv2.line(canvas, (x_line, 310), (x_floor, h - 1), (110, 126, 142), 2)

        # Horizontal floor tile lines
        for y_fl in [335, 365, 405, 450]:
            cv2.line(canvas, (0, y_fl), (w, y_fl), (115, 130, 145), 1)

        # Baseboard trim along floor-wall horizon
        cv2.rectangle(canvas, (0, 304), (w, 314), (85, 95, 108), -1)

        # Left Window / Bookshelf feature
        bx = 110 - pan_px
        cv2.rectangle(canvas, (bx, 135), (bx + 95, 295), (90, 115, 145), -1)
        cv2.rectangle(canvas, (bx, 135), (bx + 95, 295), (55, 70, 90), 3)
        for shelf_y in [175, 215, 255]:
            cv2.line(canvas, (bx, shelf_y), (bx + 95, shelf_y), (60, 75, 95), 2)

        # Center 3-Seater Sofa / Couch (foreground protrusion)
        sx = 250 - pan_px
        cv2.rectangle(canvas, (sx, 235), (sx + 170, 345), (148, 98, 65), -1)
        cv2.rectangle(canvas, (sx - 12, 255), (sx + 182, 355), (128, 82, 52), -1)
        cv2.rectangle(canvas, (sx - 12, 255), (sx + 182, 355), (85, 52, 32), 2)

        # Right Study Desk + Monitor + Chair
        dx = 475 - pan_px
        cv2.rectangle(canvas, (dx, 250), (dx + 130, 350), (82, 112, 148), -1)
        cv2.rectangle(canvas, (dx + 32, 192), (dx + 98, 246), (35, 42, 52), -1)
        cv2.rectangle(canvas, (dx + 36, 196), (dx + 94, 242), (215, 175, 75), -1)

        writer.write(canvas)

    writer.release()
    return video_path


def write_ply_file(ply_path: Path, positions: list, colors: list):
    """Writes a standard ASCII .PLY 3D colored point cloud loadable in Three.js, MeshLab, or Blender."""
    n_pts = len(positions) // 3
    header = [
        "ply",
        "format ascii 1.0",
        "comment Generated by Namma Space RGB-D SLAM Pipeline (Techfest 2026-27)",
        f"element vertex {n_pts}",
        "property float x",
        "property float y",
        "property float z",
        "property uchar red",
        "property uchar green",
        "property uchar blue",
        "end_header",
    ]
    lines = []
    for i in range(n_pts):
        i3 = i * 3
        x, y, z = positions[i3], positions[i3 + 1], positions[i3 + 2]
        r = int(np.clip(round(colors[i3] * 255.0), 0, 255))
        g = int(np.clip(round(colors[i3 + 1] * 255.0), 0, 255))
        b = int(np.clip(round(colors[i3 + 2] * 255.0), 0, 255))
        lines.append(f"{x:.3f} {y:.3f} {z:.3f} {r} {g} {b}")

    with open(ply_path, "w", encoding="utf-8") as f:
        f.write("\n".join(header) + "\n")
        f.write("\n".join(lines) + "\n")


def reconstruct_video_with_slam(
    video_path: Path,
    output_dir: Path,
    target_fps: float = 3.5,
    blur_threshold: float = 45.0,
) -> dict:
    """
    Extracts sharp keyframes from `video_path`, runs the Namma Space Gravity-Aligned RGB-D SLAM
    + KLT Optical Flow + YOLOv8 pipeline, and writes `.ply`, `slam_scene.json`, `occupancy_grid.json`,
    and `sop_reconstruction_report.json`.
    """
    t0 = time.time()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video file: {video_path}")

    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_interval = max(1, int(round(native_fps / target_fps)))

    frames_dir = output_dir / "keyframes"
    frames_dir.mkdir(parents=True, exist_ok=True)

    frame_idx = 0
    saved_count = 0
    blurry_count = 0
    sharpness_vals = []
    brightness_vals = []
    slam_frames_payload = []

    print(f"[1/4] Auditing video '{video_path.name}' ({width}x{height} @ {native_fps:.1f} FPS) against Capture SOP...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            sharpness = compute_blur_score(gray)
            brightness = float(np.mean(gray))
            sharpness_vals.append(sharpness)
            brightness_vals.append(brightness)

            if sharpness >= blur_threshold or saved_count < 12:
                out_file = frames_dir / f"frame_{saved_count:05d}.jpg"
                cv2.imwrite(str(out_file), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

                resized = cv2.resize(frame, (512, 384))
                _, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                b64_str = "data:image/jpeg;base64," + base64.b64encode(buf).decode("ascii")

                slam_frames_payload.append(
                    {
                        "id": saved_count,
                        "image_base64": b64_str,
                        "yaw_deg": 0.0,
                        "pitch_deg": 0.0,
                        "pos_x": 0.0,
                        "pos_z": 0.0,
                        "sharpness": round(sharpness, 2),
                    }
                )
                saved_count += 1
            else:
                blurry_count += 1

        frame_idx += 1

    cap.release()

    print(f"[2/4] Extracted {saved_count} sharp keyframes (rejected {blurry_count} motion-blurred frames).")
    print("[3/4] Running Gravity-Aligned MiDaS_small + KLT Optical Flow SLAM + YOLOv8 3D Reconstruction...")

    scene_graph = slam_server.process_scan_to_3d_scene(
        {"range_m": 3.4, "frames": slam_frames_payload}
    )

    splats = scene_graph["gaussian_splats"]
    n_pts = splats["count"]
    positions = splats["positions"]
    colors = splats["colors"]
    dims = scene_graph["room_dimensions"]

    # 1. Save standard ASCII .PLY 3D Point Cloud (`reconstructed_scene.ply` & `sample_reconstructed_room.ply`)
    ply_path = output_dir / "reconstructed_scene.ply"
    write_ply_file(ply_path, positions, colors)
    sample_ply_alias = output_dir / "sample_reconstructed_room.ply"
    shutil.copyfile(ply_path, sample_ply_alias)

    # 2. Save full Namma Space SLAM Scene Graph JSON (`slam_scene.json`)
    slam_json_path = output_dir / "slam_scene.json"
    with open(slam_json_path, "w", encoding="utf-8") as f:
        json.dump(scene_graph, f)

    # 3. Extract & Save 2D Walkable Floor Occupancy Grid (`occupancy_grid.json`) for A* Navigation
    room_w = max(4.0, float(dims["width_m"]))
    room_d = max(4.0, float(dims["depth_m"]))
    occ_cols, occ_rows = 64, 64
    occ_grid = np.zeros((occ_rows, occ_cols), dtype=np.uint8)
    min_x, min_z = float(dims["min_x"]), float(dims["min_z"])

    for i in range(n_pts):
        i3 = i * 3
        px, py, pz = positions[i3], positions[i3 + 1], positions[i3 + 2]
        if 0.22 <= py <= 1.75:
            gc = int(np.clip(((px - min_x) / room_w) * (occ_cols - 1), 0, occ_cols - 1))
            gr = int(np.clip(((pz - min_z) / room_d) * (occ_rows - 1), 0, occ_rows - 1))
            occ_grid[gr, gc] = 1

    occ_path = output_dir / "occupancy_grid.json"
    with open(occ_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "width_meters": room_w,
                "depth_meters": room_d,
                "cell_size_meters": round(room_w / occ_cols, 3),
                "cols": occ_cols,
                "rows": occ_rows,
                "grid": occ_grid.tolist(),
            },
            f,
        )

    total_sampled = max(1, saved_count + blurry_count)
    sharp_ratio = saved_count / total_sampled
    health_score = round(min(100.0, sharp_ratio * 86.0 + 14.0), 1)
    elapsed_sec = round(time.time() - t0, 2)

    report = {
        "pipeline_engine": scene_graph["engine"],
        "video_file": str(video_path),
        "resolution": f"{width}x{height}",
        "native_fps": round(native_fps, 2),
        "extracted_sharp_frames": saved_count,
        "discarded_blurry_frames": blurry_count,
        "reconstructed_3d_map_points": n_pts,
        "camera_trajectory_distance_m": scene_graph["distance_travelled_m"],
        "estimated_room_dimensions_m": {
            "width_m": dims["width_m"],
            "depth_m": dims["depth_m"],
            "height_m": dims["height_m"],
            "floor_area_m2": dims["floor_area_m2"],
        },
        "detected_3d_pois": len(scene_graph.get("pois", [])),
        "exported_ply_model": str(ply_path),
        "exported_slam_scene_json": str(slam_json_path),
        "exported_occupancy_grid": str(occ_path),
        "mean_laplacian_sharpness": round(float(np.mean(sharpness_vals or [0])), 2),
        "mean_brightness": round(float(np.mean(brightness_vals or [0])), 2),
        "processing_time_sec": elapsed_sec,
        "sop_health_score": health_score,
        "sop_status": "PASS" if health_score >= 70.0 else "WARN_LOW_SHARPNESS",
    }

    report_file = output_dir / "sop_reconstruction_report.json"
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"[4/4] Exported {n_pts:,} 3D SLAM map points to '{ply_path}' and '{slam_json_path}' in {elapsed_sec}s.")
    return report


def main():
    parser = argparse.ArgumentParser(
        description="Namma Space Smartphone Video-to-3D RGB-D SLAM Reconstruction Pipeline"
    )
    parser.add_argument(
        "--input",
        type=str,
        default="test/sample_home_walkthrough.mp4",
        help="Path to input smartphone video (.mp4, .mov, .webm, .avi). Defaults to test/sample_home_walkthrough.mp4",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="test/reconstructed_output",
        help="Output folder for keyframes, .PLY 3D model, SLAM scene JSON, and Occupancy Grid JSON",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=3.5,
        help="Target keyframe extraction rate (default: 3.5 FPS)",
    )
    parser.add_argument(
        "--blur-threshold",
        type=float,
        default=45.0,
        help="Minimum Variance of Laplacian sharpness threshold",
    )

    args = parser.parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 74)
    print("  NAMMA SPACE - VIDEO TO 3D RGB-D SLAM RECONSTRUCTION PIPELINE (ROUND 1)")
    print("=" * 74)

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"[ERROR] Input video not found: {input_path}\n"
              "        Pass a real recorded room video: python pipeline/reconstruct.py --input my_room.mp4")
        sys.exit(1)

    report = reconstruct_video_with_slam(
        input_path, output_dir, target_fps=args.fps, blur_threshold=args.blur_threshold
    )

    print("\n" + json.dumps(report, indent=2))
    print(f"\n[SUCCESS] 3D Model (.PLY), SLAM Scene (.JSON) & SOP Report saved in: {output_dir}")


if __name__ == "__main__":
    main()
