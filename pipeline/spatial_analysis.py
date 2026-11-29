"""
Namma Space — Experimental Read-Only Structural Recognition (`pipeline/spatial_analysis.py`)
==========================================================================================
Strictly read-only analysis of reconstructed point clouds, surface mesh normals,
and YOLO object detections to identify candidate indoor structural elements:
  - floor, wall, ceiling, furniture, potential_opening (unconfirmed), unknown

NEVER modifies point coordinates, mesh vertices, camera poses, or depth estimates.
"""

import math
from typing import Any, Dict, List

import numpy as np


def analyze_structure(scene_graph: Dict[str, Any]) -> Dict[str, Any]:
    """
    Produces an experimental, read-only structural classification report from
    a validated scene_graph. Returns a dict safe to attach as
    `scene_graph["experimental_spatial_analysis"]`.
    """
    splats = scene_graph.get("gaussian_splats") or {}
    pos_flat = splats.get("positions") or []
    meshes = scene_graph.get("surface_meshes") or []
    obstacles = scene_graph.get("obstacles") or []

    if len(pos_flat) < 30 or len(pos_flat) % 3 != 0:
        return {
            "status": "insufficient_data",
            "read_only": True,
            "candidates": [],
            "summary": {"floor": 0, "wall": 0, "ceiling": 0, "furniture": 0, "potential_opening": 0, "unknown": 0},
        }

    P = np.asarray(pos_flat, dtype=np.float64).reshape(-1, 3)
    valid = np.isfinite(P).all(axis=1)
    P = P[valid]
    if len(P) < 10:
        return {
            "status": "insufficient_data",
            "read_only": True,
            "candidates": [],
            "summary": {"floor": 0, "wall": 0, "ceiling": 0, "furniture": 0, "potential_opening": 0, "unknown": 0},
        }

    candidates: List[Dict[str, Any]] = []
    classified_mask = np.zeros(len(P), dtype=bool)

    min_y = float(np.percentile(P[:, 1], 2))
    max_y = float(np.percentile(P[:, 1], 98))

    # 1. Candidate Floor (near min_y, upward-facing mesh normals if available)
    floor_mask = (P[:, 1] >= min_y - 0.08) & (P[:, 1] <= min_y + 0.14)
    floor_count = int(floor_mask.sum())
    mesh_up_ratio = None
    if meshes and meshes[0].get("normals"):
        N = np.asarray(meshes[0]["normals"], dtype=np.float64).reshape(-1, 3)
        MV = np.asarray(meshes[0]["vertices"], dtype=np.float64).reshape(-1, 3)
        m_floor = (MV[:, 1] <= min_y + 0.18) & (np.abs(N[:, 1]) > 0.72)
        if len(MV) > 0:
            mesh_up_ratio = round(float(m_floor.sum()) / max(1, int((MV[:, 1] <= min_y + 0.18).sum())), 3)

    if floor_count >= 50:
        fp = P[floor_mask]
        classified_mask |= floor_mask
        conf = round(min(0.9, 0.45 + 0.3 * min(1.0, floor_count / 1500.0) + (0.15 * (mesh_up_ratio or 0.5))), 3)
        candidates.append({
            "id": "struct_floor_0",
            "classification": "floor",
            "confidence": conf,
            "supporting_evidence": {
                "point_count": floor_count,
                "elevation_y_m": round(float(np.median(fp[:, 1])), 3),
                "extent_x_m": round(float(fp[:, 0].max() - fp[:, 0].min()), 2),
                "extent_z_m": round(float(fp[:, 2].max() - fp[:, 2].min()), 2),
                "mesh_horizontal_normal_ratio": mesh_up_ratio,
            },
            "source_observations": "point_cloud_elevation + mesh_normals",
            "geometry_ids": ["gaussian_splats", "surface_meshes[0]"] if meshes else ["gaussian_splats"],
        })

    # 2. Candidate Ceiling (only if points exist above 1.9m)
    if max_y > 1.9:
        ceil_mask = (P[:, 1] >= max_y - 0.15) & (P[:, 1] <= max_y + 0.08)
        ceil_count = int(ceil_mask.sum())
        if ceil_count >= 50:
            classified_mask |= ceil_mask
            candidates.append({
                "id": "struct_ceiling_0",
                "classification": "ceiling",
                "confidence": round(min(0.85, 0.4 + 0.4 * min(1.0, ceil_count / 1000.0)), 3),
                "supporting_evidence": {
                    "point_count": ceil_count,
                    "elevation_y_m": round(float(np.median(P[ceil_mask, 1])), 3),
                },
                "source_observations": "point_cloud_elevation",
                "geometry_ids": ["gaussian_splats"],
            })

    # 3. Candidate Walls (vertical planar bands via 2D XZ RANSAC, non-Manhattan)
    band_idx = np.where((P[:, 1] > min_y + 0.20) & (P[:, 1] < max(min_y + 0.6, max_y - 0.15)))[0]
    remaining = band_idx.copy()
    rng = np.random.default_rng(42)
    wall_id = 0

    for _ in range(5):
        if len(remaining) < 120:
            break
        sample = remaining[rng.choice(len(remaining), min(len(remaining), 4000), replace=False)]
        xz = P[sample][:, [0, 2]]
        best, best_cnt = None, 0
        for _ in range(80):
            i, j = rng.choice(len(xz), 2, replace=False)
            d = xz[j] - xz[i]
            L = float(np.linalg.norm(d))
            if L < 0.35:
                continue
            nrm = np.array([-d[1], d[0]]) / L
            cnt = int((np.abs((xz - xz[i]) @ nrm) < 0.07).sum())
            if cnt > best_cnt:
                best, best_cnt = (xz[i].copy(), nrm), cnt
        if best is None or best_cnt < max(60, int(0.08 * len(sample))):
            break
        p0, nrm = best
        dist = (P[remaining][:, [0, 2]] - p0) @ nrm
        hit = np.abs(dist) < 0.07
        tdir = np.array([nrm[1], -nrm[0]])
        along = np.sort((P[remaining][hit][:, [0, 2]] - p0) @ tdir)
        span_m = float(along[-1] - along[0]) if len(along) > 1 else 0.0
        if span_m < 0.5:
            remaining = remaining[~hit]
            continue

        hit_idx = remaining[hit]
        classified_mask[hit_idx] = True
        candidates.append({
            "id": f"struct_wall_{wall_id}",
            "classification": "wall",
            "confidence": round(min(0.85, 0.4 + 0.45 * min(1.0, len(hit_idx) / 800.0)), 3),
            "supporting_evidence": {
                "point_count": int(len(hit_idx)),
                "length_m": round(span_m, 2),
                "normal_xz": [round(float(nrm[0]), 3), round(float(nrm[1]), 3)],
            },
            "source_observations": "point_cloud_2d_ransac",
            "geometry_ids": ["gaussian_splats"],
        })

        # Check for large gaps (> 0.45m) along the wall line as unconfirmed potential openings
        if len(along) > 10:
            gaps = np.diff(along)
            big_gaps = np.where(gaps > 0.45)[0]
            for gi in big_gaps[:2]:
                candidates.append({
                    "id": f"struct_opening_{wall_id}_{int(gi)}",
                    "classification": "potential_opening",
                    "confirmed": False,
                    "confidence": 0.35,
                    "supporting_evidence": {
                        "gap_width_m": round(float(gaps[gi]), 2),
                        "parent_wall_id": f"struct_wall_{wall_id}",
                        "note": "Unobserved gap along wall plane; could be doorway or occlusion.",
                    },
                    "source_observations": "wall_line_gap_analysis",
                    "geometry_ids": ["gaussian_splats"],
                })

        wall_id += 1
        remaining = remaining[~hit]

    # 4. Candidate Furniture from object detections
    for obs in obstacles:
        candidates.append({
            "id": f"struct_furn_{obs.get('id', len(candidates))}",
            "classification": "furniture",
            "confidence": round(float(obs.get("confidence", 0.5)), 3),
            "supporting_evidence": {
                "class_name": obs.get("class_name", "unknown"),
                "position": [obs.get("x"), obs.get("y"), obs.get("z")],
            },
            "source_observations": "yolo_detection",
            "geometry_ids": [obs.get("id", "obstacle")],
        })

    # 5. Unknown / unclassified points
    unknown_count = int((~classified_mask).sum())
    if unknown_count > 0:
        candidates.append({
            "id": "struct_unknown_0",
            "classification": "unknown",
            "confidence": 1.0,
            "supporting_evidence": {"point_count": unknown_count},
            "source_observations": "unclassified_points",
            "geometry_ids": ["gaussian_splats"],
        })

    summary = {}
    for c in candidates:
        k = c["classification"]
        summary[k] = summary.get(k, 0) + 1

    return {
        "status": "ok",
        "read_only": True,
        "candidates": candidates,
        "summary": summary,
    }
