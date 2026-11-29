"""
Namma Space — Phase 2.7B: Turn-Aware Corridor Reconstruction & Topology
======================================================================
Distinguishes physical walking turns from camera pivots, builds a conservative
corridor topology graph grounded in observed trajectory and walkable floor,
and exposes diagnostics without fabricating unseen corridors.
"""

import math
import numpy as np


def _wrap_angle_deg(deg: float) -> float:
    """Wrap angle in degrees to (-180, 180]."""
    a = (deg + 180.0) % 360.0 - 180.0
    return 180.0 if a <= -180.0 else a


def _smooth_xz(pts_xz: np.ndarray, window: int = 3) -> np.ndarray:
    """Simple temporal moving average over XZ positions."""
    n = len(pts_xz)
    if n <= 2 or window <= 1:
        return pts_xz.copy()
    half = window // 2
    out = np.zeros_like(pts_xz)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out[i] = pts_xz[lo:hi].mean(axis=0)
    return out


def analyze_pose_history_and_turns(
    pose_history: list,
    min_arm_dist_m: float = 0.35,
    min_turn_deg: float = 22.0,
    merge_dist_m: float = 0.65,
) -> dict:
    """
    Analyze per-frame pose_history to:
      1. Count reliable vs ambiguous poses.
      2. Distinguish camera pivots (rotation without translation) from walking turns.
      3. Detect physical walking turns using smoothed XZ translation vectors
         (never relying solely on camera yaw).
    """
    if not pose_history:
        return {
            "reliable_pose_count": 0,
            "ambiguous_pose_count": 0,
            "pivot_events": [],
            "walking_turns": [],
            "pivot_count": 0,
            "turn_count": 0,
        }

    reliable_indices = []
    ambiguous_count = 0
    pivots = []

    for idx, p in enumerate(pose_history):
        conf = float(p.get("tracking_confidence", 1.0))
        trans = float(p.get("translation_m", 0.0))
        rot = float(p.get("rot_deg", 0.0))
        is_rel = bool(p.get("reliable", conf >= 0.45))

        if is_rel and conf >= 0.45:
            reliable_indices.append(idx)
        else:
            ambiguous_count += 1

        # Camera pivot: substantial rotation while barely translating
        if is_rel and rot >= 6.0 and trans < 0.08:
            pos = p.get("position", [0.0, 1.4, 0.0])
            pivots.append({
                "frame_id": int(p.get("frame_id", idx)),
                "position": [round(float(v), 3) for v in pos],
                "rot_deg": round(rot, 2),
                "translation_m": round(trans, 3),
                "classification": "camera_pivot",
            })

    if len(reliable_indices) < 4:
        return {
            "reliable_pose_count": len(reliable_indices),
            "ambiguous_pose_count": ambiguous_count,
            "pivot_events": pivots,
            "walking_turns": [],
            "pivot_count": len(pivots),
            "turn_count": 0,
        }

    rel_poses = [pose_history[i] for i in reliable_indices]
    pts = np.array([p.get("position", [0.0, 1.4, 0.0]) for p in rel_poses], dtype=np.float64)
    pts_xz = _smooth_xz(pts[:, [0, 2]], window=3)
    n_rel = len(rel_poses)

    # Check total net displacement: pure camera pivot has tiny XZ span
    xz_span = float(np.linalg.norm(pts_xz.max(axis=0) - pts_xz.min(axis=0)))
    if xz_span < min_arm_dist_m * 1.4:
        return {
            "reliable_pose_count": n_rel,
            "ambiguous_pose_count": ambiguous_count,
            "pivot_events": pivots,
            "walking_turns": [],
            "pivot_count": len(pivots),
            "turn_count": 0,
        }

    # Evaluate incoming & outgoing movement vectors at each interior reliable pose
    raw_candidates = []
    for i in range(2, n_rel - 2):
        # Step 1 frame clear of the smoothed corner vertex for accurate incoming/outgoing angle
        in_end = i - 1
        j_back = in_end - 1
        while j_back > 0 and float(np.linalg.norm(pts_xz[in_end] - pts_xz[j_back])) < min_arm_dist_m:
            j_back -= 1
        v_in = pts_xz[in_end] - pts_xz[j_back]
        len_in = float(np.linalg.norm(v_in))

        out_start = i + 1
        j_fwd = out_start + 1
        while j_fwd < n_rel - 1 and float(np.linalg.norm(pts_xz[j_fwd] - pts_xz[out_start])) < min_arm_dist_m:
            j_fwd += 1
        v_out = pts_xz[j_fwd] - pts_xz[out_start]
        len_out = float(np.linalg.norm(v_out))

        if len_in < min_arm_dist_m or len_out < min_arm_dist_m:
            continue

        u_in = v_in / len_in
        u_out = v_out / len_out

        # Signed angle from u_in to u_out in XZ plane (atan2(cross, dot))
        cross_y = float(u_in[0] * u_out[1] - u_in[1] * u_out[0])
        dot_io = float(np.clip(u_in[0] * u_out[0] + u_in[1] * u_out[1], -1.0, 1.0))
        signed_deg = _wrap_angle_deg(math.degrees(math.atan2(cross_y, dot_io)))

        if abs(signed_deg) < min_turn_deg:
            continue

        # Check local tracking confidence & yaw agreement (supplementary only)
        win_confs = [float(rel_poses[k].get("tracking_confidence", 1.0)) for k in range(j_back, j_fwd + 1)]
        mean_conf = float(np.mean(win_confs))
        if mean_conf < 0.45:
            continue

        yaw_in = float(rel_poses[j_back].get("yaw_deg", 0.0))
        yaw_out = float(rel_poses[j_fwd].get("yaw_deg", 0.0))
        yaw_delta = abs(_wrap_angle_deg(yaw_out - yaw_in))
        classification = "direction_change" if yaw_delta >= 15.0 else "walking_turn"

        turn_conf = round(
            min(1.0, 0.55 * mean_conf + 0.25 * min(1.0, min(len_in, len_out) / 0.8) + 0.20 * min(1.0, abs(signed_deg) / 90.0)),
            3,
        )

        raw_candidates.append({
            "rel_idx": i,
            "position": [round(float(pts[i, 0]), 3), round(float(pts[i, 1]), 3), round(float(pts[i, 2]), 3)],
            "xz": pts_xz[i],
            "incoming_dir": [round(float(u_in[0]), 4), round(float(u_in[1]), 4)],
            "outgoing_dir": [round(float(u_out[0]), 4), round(float(u_out[1]), 4)],
            "signed_angle_deg": round(signed_deg, 1),
            "confidence": turn_conf,
            "frame_range": [
                int(rel_poses[j_back].get("frame_id", j_back)),
                int(rel_poses[j_fwd].get("frame_id", j_fwd)),
            ],
            "classification": classification,
        })

    # Non-maximum suppression / hysteresis: merge consecutive turn peaks within merge_dist_m
    merged = []
    for cand in raw_candidates:
        if not merged:
            merged.append(cand)
            continue
        prev = merged[-1]
        dist_m = float(np.linalg.norm(cand["xz"] - prev["xz"]))
        same_sign = (cand["signed_angle_deg"] * prev["signed_angle_deg"]) > 0
        if dist_m < merge_dist_m and same_sign:
            # Keep the peak with stronger angle * confidence
            if abs(cand["signed_angle_deg"]) * cand["confidence"] > abs(prev["signed_angle_deg"]) * prev["confidence"]:
                merged[-1] = cand
        else:
            merged.append(cand)

    walking_turns = []
    for c in merged:
        c_out = {k: v for k, v in c.items() if k not in ("rel_idx", "xz")}
        walking_turns.append(c_out)

    return {
        "reliable_pose_count": n_rel,
        "ambiguous_pose_count": ambiguous_count,
        "pivot_events": pivots,
        "walking_turns": walking_turns,
        "pivot_count": len(pivots),
        "turn_count": len(walking_turns),
    }


def build_corridor_graph(
    pose_history: list,
    turn_analysis: dict,
    points_3d: np.ndarray = None,
    default_width_m: float = 1.4,
) -> dict:
    """
    Build a conservative topological corridor graph from observed reliable poses and turns.
    Never fabricates shortcuts across unconnected regions solely based on Euclidean proximity.
    """
    rel_poses = [p for p in (pose_history or []) if bool(p.get("reliable", float(p.get("tracking_confidence", 1.0)) >= 0.45))]
    if len(rel_poses) < 2:
        return {
            "nodes": [],
            "edges": [],
            "node_count": 0,
            "edge_count": 0,
            "connected_components": 0,
        }

    pts = np.array([p.get("position", [0.0, 1.4, 0.0]) for p in rel_poses], dtype=np.float64)
    start_pos = [round(float(v), 3) for v in pts[0]]
    end_pos = [round(float(v), 3) for v in pts[-1]]

    nodes = [
        {"id": "cor-node-start", "kind": "endpoint", "position": start_pos, "frame_id": int(rel_poses[0].get("frame_id", 0))},
    ]

    turns = turn_analysis.get("walking_turns", [])
    for idx, t in enumerate(turns):
        nodes.append({
            "id": f"cor-node-turn-{idx + 1}",
            "kind": "bend",
            "position": t["position"],
            "signed_angle_deg": t["signed_angle_deg"],
            "confidence": t["confidence"],
            "frame_range": t["frame_range"],
        })

    # Only add distinct end node if trajectory actually moved >= 0.25m from start/last turn
    last_pos = np.array(nodes[-1]["position"], dtype=np.float64)
    if float(np.linalg.norm(pts[-1, [0, 2]] - last_pos[[0, 2]])) >= 0.25 or len(nodes) == 1:
        nodes.append({
            "id": "cor-node-end",
            "kind": "endpoint",
            "position": end_pos,
            "frame_id": int(rel_poses[-1].get("frame_id", len(rel_poses) - 1)),
        })

    edges = []
    for i in range(len(nodes) - 1):
        na, nb = nodes[i], nodes[i + 1]
        pa = np.array(na["position"], dtype=np.float64)
        pb = np.array(nb["position"], dtype=np.float64)
        dz = pb[2] - pa[2]
        dx = pb[0] - pa[0]
        length = float(math.hypot(dx, dz))
        if length < 0.05:
            continue
        dir_xz = [round(dx / length, 4), round(dz / length, 4)]

        # Estimate corridor width from nearby 3D points if available
        est_width = default_width_m
        if points_3d is not None and len(points_3d) >= 20:
            mid = 0.5 * (pa + pb)
            perp = np.array([-dir_xz[1], dir_xz[0]])
            rel_p = points_3d[:, [0, 2]] - mid[[0, 2]]
            along_mask = np.abs(rel_p @ np.array(dir_xz)) <= max(0.5, length * 0.5)
            y_mask = (points_3d[:, 1] >= 0.25) & (points_3d[:, 1] <= 2.0)
            seg_pts = rel_p[along_mask & y_mask]
            if len(seg_pts) >= 12:
                lat = seg_pts @ perp
                est_width = round(float(np.clip(np.percentile(lat, 95) - np.percentile(lat, 5), 0.7, 5.0)), 2)

        edges.append({
            "id": f"cor-edge-{i + 1}",
            "from_node": na["id"],
            "to_node": nb["id"],
            "length_m": round(length, 2),
            "width_m": est_width,
            "direction": dir_xz,
            "confidence": round(float(np.mean([float(p.get("tracking_confidence", 1.0)) for p in rel_poses])), 3),
            "kind": "corridor",
        })

    return {
        "nodes": nodes,
        "edges": edges,
        "node_count": len(nodes),
        "edge_count": len(edges),
        "connected_components": 1 if edges else (1 if nodes else 0),
    }
