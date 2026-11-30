/**
 * Namma Space — Phase 2.6: Reconstruction Studio
 * Camera configuration validation/persistence, real image-based capture diagnostics,
 * and honest Reconstruction Quality Report formatting.
 */

export const SCAN_SETTINGS_STORAGE_KEY = 'nammaSpace.scanSettings.v1';

export const DEFAULT_SCAN_SETTINGS = Object.freeze({
  profile: 'default_smartphone',
  hfov_deg: 62,
  cam_height_m: 1.4,
  init_pitch_deg: 14,
  range_m: 3.2
});

export const SCAN_SETTING_BOUNDS = Object.freeze({
  hfov_deg: { min: 35, max: 110, label: 'Horizontal FOV (deg)' },
  cam_height_m: { min: 0.5, max: 2.5, label: 'Camera height (m)' },
  init_pitch_deg: { min: -45, max: 45, label: 'Initial pitch (deg)' },
  range_m: { min: 1.5, max: 8.0, label: 'Depth range (m)' }
});

/**
 * Validate camera / reconstruction settings.
 * @param {Partial<typeof DEFAULT_SCAN_SETTINGS>} settings
 * @returns {{ valid: boolean, errors: string[], normalized: typeof DEFAULT_SCAN_SETTINGS }}
 */
export function validateScanSettings(settings = {}) {
  const src = settings && typeof settings === 'object' ? settings : {};
  const errors = [];

  const profile =
    src.profile === 'custom' || src.profile === 'default_smartphone'
      ? src.profile
      : DEFAULT_SCAN_SETTINGS.profile;

  const normalized = { profile };

  for (const [key, bounds] of Object.entries(SCAN_SETTING_BOUNDS)) {
    const raw = src[key] ?? DEFAULT_SCAN_SETTINGS[key];
    const num = Number(raw);
    if (!Number.isFinite(num)) {
      errors.push(`${bounds.label} must be a valid number.`);
      normalized[key] = DEFAULT_SCAN_SETTINGS[key];
    } else if (num < bounds.min || num > bounds.max) {
      errors.push(`${bounds.label} must be between ${bounds.min} and ${bounds.max}.`);
      normalized[key] = num;
    } else {
      normalized[key] = Number(num.toFixed(2));
    }
  }

  return {
    valid: errors.length === 0,
    errors,
    normalized
  };
}

/**
 * Load persisted scan settings from storage, falling back to DEFAULT_SCAN_SETTINGS.
 */
export function loadScanSettings(storage = globalThis?.localStorage) {
  if (!storage || typeof storage.getItem !== 'function') {
    return { ...DEFAULT_SCAN_SETTINGS };
  }
  try {
    const raw = storage.getItem(SCAN_SETTINGS_STORAGE_KEY);
    if (!raw) return { ...DEFAULT_SCAN_SETTINGS };
    const parsed = JSON.parse(raw);
    const check = validateScanSettings(parsed);
    return check.valid ? check.normalized : { ...DEFAULT_SCAN_SETTINGS };
  } catch {
    return { ...DEFAULT_SCAN_SETTINGS };
  }
}

/**
 * Persist valid scan settings to storage.
 */
export function saveScanSettings(settings, storage = globalThis?.localStorage) {
  const check = validateScanSettings(settings);
  if (!check.valid) return check;
  if (storage && typeof storage.setItem === 'function') {
    try {
      storage.setItem(SCAN_SETTINGS_STORAGE_KEY, JSON.stringify(check.normalized));
    } catch {
      // Ignore quota / private mode storage errors
    }
  }
  return check;
}

/**
 * Compute real image-based diagnostics for a single RGBA frame buffer.
 * Uses Variance of Laplacian for sharpness, luminance mean/stddev for brightness/contrast,
 * and mean absolute luminance delta against prevLuma for frame redundancy.
 *
 * @param {Uint8ClampedArray|Uint8Array|number[]} rgba
 * @param {number} width
 * @param {number} height
 * @param {Float32Array|null} [prevLuma=null]
 * @returns {{ sharpness: number, brightness: number, contrast: number, frameDiff: number|null, lumaArray: Float32Array }}
 */
export function analyzeFrameCaptureDiagnostics(rgba, width, height, prevLuma = null) {
  const w = Math.max(1, Math.floor(width || 0));
  const h = Math.max(1, Math.floor(height || 0));
  const n = w * h;
  const lumaArray = new Float32Array(n);

  if (!rgba || rgba.length < n * 4) {
    return { sharpness: 0, brightness: 0, contrast: 0, frameDiff: null, lumaArray };
  }

  let sumLuma = 0;
  let sumLumaSq = 0;
  for (let i = 0; i < n; i++) {
    const idx = i * 4;
    const y = 0.299 * rgba[idx] + 0.587 * rgba[idx + 1] + 0.114 * rgba[idx + 2];
    lumaArray[i] = y;
    sumLuma += y;
    sumLumaSq += y * y;
  }

  const brightness = sumLuma / n;
  const variance = Math.max(0, sumLumaSq / n - brightness * brightness);
  const contrast = Math.sqrt(variance);

  // 4-neighbor Laplacian variance over interior pixels
  let lapSum = 0;
  let lapSqSum = 0;
  let lapCount = 0;
  if (w >= 3 && h >= 3) {
    for (let y = 1; y < h - 1; y++) {
      const row = y * w;
      for (let x = 1; x < w - 1; x++) {
        const c = row + x;
        const lap =
          4 * lumaArray[c] -
          lumaArray[c - 1] -
          lumaArray[c + 1] -
          lumaArray[c - w] -
          lumaArray[c + w];
        lapSum += lap;
        lapSqSum += lap * lap;
        lapCount++;
      }
    }
  }

  const lapMean = lapCount > 0 ? lapSum / lapCount : 0;
  const sharpness = lapCount > 0 ? Math.max(0, lapSqSum / lapCount - lapMean * lapMean) : 0;

  let frameDiff = null;
  if (prevLuma && prevLuma.length === n) {
    let diffSum = 0;
    for (let i = 0; i < n; i++) {
      diffSum += Math.abs(lumaArray[i] - prevLuma[i]);
    }
    frameDiff = diffSum / n;
  }

  return {
    sharpness: Number(sharpness.toFixed(2)),
    brightness: Number(brightness.toFixed(2)),
    contrast: Number(contrast.toFixed(2)),
    frameDiff: frameDiff === null ? null : Number(frameDiff.toFixed(2)),
    lumaArray
  };
}

/**
 * Aggregate per-frame diagnostics and produce honest capture warnings.
 * Never discards frames silently.
 */
export function summarizeCaptureDiagnostics(frameStats = [], videoMeta = {}) {
  const count = frameStats.length;
  const durationSec = Number(videoMeta.durationSec || 0);
  const width = Number(videoMeta.width || 0);
  const height = Number(videoMeta.height || 0);

  if (count === 0) {
    return {
      frameCount: 0,
      durationSec,
      width,
      height,
      meanSharpness: 0,
      minSharpness: 0,
      meanBrightness: 0,
      exposureSpread: 0,
      meanContrast: 0,
      redundantFrameRatio: 0,
      warnings: [{ level: 'warn', code: 'no_frames', message: 'No frames extracted from video.' }]
    };
  }

  let sumSharp = 0;
  let minSharp = Infinity;
  let blurryFrames = 0;
  let sumBright = 0;
  let minBright = Infinity;
  let maxBright = -Infinity;
  let sumContrast = 0;
  let diffCount = 0;
  let redundantCount = 0;

  for (const f of frameStats) {
    const s = Number(f.sharpness || 0);
    const b = Number(f.brightness || 0);
    const c = Number(f.contrast || 0);
    sumSharp += s;
    if (s < minSharp) minSharp = s;
    if (s < 35) blurryFrames++;
    sumBright += b;
    if (b < minBright) minBright = b;
    if (b > maxBright) maxBright = b;
    sumContrast += c;
    if (f.frameDiff !== null && f.frameDiff !== undefined) {
      diffCount++;
      if (f.frameDiff < 2.0) redundantCount++;
    }
  }

  const meanSharpness = Number((sumSharp / count).toFixed(1));
  const meanBrightness = Number((sumBright / count).toFixed(1));
  const exposureSpread = Number((maxBright - minBright).toFixed(1));
  const meanContrast = Number((sumContrast / count).toFixed(1));
  const redundantFrameRatio = diffCount > 0 ? Number((redundantCount / diffCount).toFixed(2)) : 0;

  const warnings = [];
  if (durationSec > 0 && durationSec < 4) {
    warnings.push({
      level: 'warn',
      code: 'short_duration',
      message: `Short clip (${durationSec.toFixed(1)}s). Walk slowly for 8–20s to improve room coverage.`
    });
  }
  if (width > 0 && height > 0 && Math.min(width, height) < 320) {
    warnings.push({
      level: 'warn',
      code: 'low_resolution',
      message: `Low source resolution (${width}x${height}). Feature tracking may degrade.`
    });
  }
  if (meanBrightness < 45) {
    warnings.push({
      level: 'warn',
      code: 'dark_video',
      message: `Video is dark (mean luminance ${meanBrightness}/255). Turn on room lights for better tracking.`
    });
  } else if (meanBrightness > 220) {
    warnings.push({
      level: 'warn',
      code: 'overexposed_video',
      message: `Video is overexposed (mean luminance ${meanBrightness}/255).`
    });
  }
  if (meanSharpness < 40 || blurryFrames / count > 0.4) {
    warnings.push({
      level: 'warn',
      code: 'motion_blur',
      message: `Low sharpness detected (mean Laplacian variance ${meanSharpness}). Move the camera more slowly.`
    });
  }
  if (meanContrast < 22) {
    warnings.push({
      level: 'warn',
      code: 'low_texture',
      message: `Low scene contrast (${meanContrast}). Plain walls without texture reduce tracking stability.`
    });
  }
  if (exposureSpread > 55) {
    warnings.push({
      level: 'info',
      code: 'exposure_shift',
      message: `Noticeable exposure variation across frames (${exposureSpread} luminance span).`
    });
  }
  if (redundantFrameRatio > 0.35) {
    warnings.push({
      level: 'info',
      code: 'redundant_frames',
      message: `${Math.round(redundantFrameRatio * 100)}% of sampled frames have minimal motion.`
    });
  }

  return {
    frameCount: count,
    durationSec: Number(durationSec.toFixed(1)),
    width,
    height,
    meanSharpness,
    minSharpness: Number((minSharp === Infinity ? 0 : minSharp).toFixed(1)),
    meanBrightness,
    exposureSpread,
    meanContrast,
    redundantFrameRatio,
    warnings
  };
}

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

/**
 * Build structured Reconstruction Quality Report data from a sceneGraph + optional captureSummary.
 * Never invents a fake "3D accuracy %" or equates tracking rate with metric scale accuracy.
 */
export function buildReconstructionReportData(sceneGraph = {}, captureSummary = null) {
  const sg = sceneGraph && typeof sceneGraph === 'object' ? sceneGraph : {};
  const q = sg.quality && typeof sg.quality === 'object' ? sg.quality : {};
  const bounds = sg.room_dimensions || sg.room_bounds || sg.bounds || {};
  const camCfg = sg.camera_config || sg.metadata?.camera_config || null;

  const trackingRate =
    typeof q.tracking_success_rate === 'number'
      ? `${(q.tracking_success_rate * 100).toFixed(0)}%`
      : 'N/A';

  const splatCount = Array.isArray(sg.splats)
    ? sg.splats.length
    : Number(sg.gaussian_splat_count || sg.gaussian_splats?.count || sg.splat_count || sg.point_count || 0);

  const surfaceTriangles =
    typeof q.surface_triangle_count === 'number'
      ? q.surface_triangle_count
      : Array.isArray(sg.surface_meshes)
        ? sg.surface_meshes.reduce((acc, m) => acc + (m.indices ? Math.floor(m.indices.length / 3) : 0), 0)
        : 0;

  const angularCoverage =
    typeof q.angular_coverage_deg === 'number'
      ? q.angular_coverage_deg
      : typeof bounds.angular_coverage_deg === 'number'
        ? bounds.angular_coverage_deg
        : null;

  let poseConsistencyText = 'N/A';
  if (typeof q.pose_consistency === 'string') {
    poseConsistencyText = q.pose_consistency;
  } else if (q.pose_consistency && typeof q.pose_consistency === 'object') {
    const pc = q.pose_consistency;
    if (pc.loop_closure_candidate && typeof pc.endpoint_drift_m === 'number') {
      poseConsistencyText = `Loop candidate (drift ${pc.endpoint_drift_m.toFixed(2)}m)`;
    } else if (typeof pc.mean_confidence === 'number') {
      poseConsistencyText = `Mean conf ${(pc.mean_confidence * 100).toFixed(0)}%`;
    } else {
      poseConsistencyText = 'Tracked';
    }
  }

  const warnings = [];
  if (captureSummary && Array.isArray(captureSummary.warnings)) {
    for (const w of captureSummary.warnings) {
      warnings.push(w.message || String(w));
    }
  }
  if (Array.isArray(q.warnings)) {
    for (const w of q.warnings) {
      warnings.push(typeof w === 'string' ? w : w.message || JSON.stringify(w));
    }
  }

  return {
    capture: captureSummary
      ? {
          resolution: captureSummary.width && captureSummary.height ? `${captureSummary.width}x${captureSummary.height}` : 'Unknown',
          durationSec: captureSummary.durationSec ?? 'N/A',
          frameCount: captureSummary.frameCount ?? 0,
          meanSharpness: captureSummary.meanSharpness ?? 'N/A',
          meanBrightness: captureSummary.meanBrightness ?? 'N/A',
          meanContrast: captureSummary.meanContrast ?? 'N/A'
        }
      : null,
    tracking: {
      trackingSuccessRate: trackingRate,
      skippedFrames: q.tracking_skipped_frames ?? sg.tracking_skipped_frames ?? 'N/A',
      angularCoverageDeg: angularCoverage !== null ? `${angularCoverage.toFixed(1)}°` : 'N/A',
      poseConsistency: poseConsistencyText
    },
    geometry: {
      splatCount,
      surfaceTriangles,
      spatialBinDensityPct:
        typeof q.spatial_bin_density_pct === 'number' ? `${q.spatial_bin_density_pct.toFixed(1)}%` : 'N/A',
      occupiedBins: q.occupied_spatial_bins ?? 'N/A',
      totalBboxBins: q.total_bbox_bins ?? 'N/A',
      surfaceConfidence: q.surface_confidence ?? 'N/A',
      regularizationConfidence: q.regularization_confidence ?? 'N/A'
    },
    alignment: (() => {
      const ad = q.alignment_diagnostics;
      if (!ad || typeof ad !== 'object') {
        return {
          status: q.regularization_confidence || 'Unavailable',
          floorNormal: 'Unavailable',
          inlierRatio: 'Unavailable',
          rmsResidual: 'Unavailable',
          appliedRotation: 'Unavailable',
          regularizationApplied: q.regularization_confidence === 'applied' ? 'Yes' : 'No',
          wallSnapping: 'Unavailable',
          reason: 'Alignment diagnostics not reported by this scan.'
        };
      }
      return {
        status: ad.status || 'unknown',
        floorNormal: Array.isArray(ad.estimated_normal)
          ? `(${ad.estimated_normal.map((v) => Number(v).toFixed(3)).join(', ')})`
          : 'Unavailable',
        inlierRatio: typeof ad.inlier_ratio === 'number' ? `${(ad.inlier_ratio * 100).toFixed(1)}%` : 'Unavailable',
        rmsResidual: typeof ad.rms_residual_m === 'number' ? `${ad.rms_residual_m.toFixed(4)} m` : 'Unavailable',
        appliedRotation: typeof ad.applied_rotation_deg === 'number' ? `${ad.applied_rotation_deg.toFixed(2)}°` : 'Unavailable',
        regularizationApplied: ad.regularization_applied ? 'Applied' : 'Preserved original',
        wallSnapping: ad.wall_snapping_applied ? `Yes (${ad.walls_snapped_count} planes)` : 'No',
        reason: ad.reason || ''
      };
    })(),
    slamReliability: (() => {
      const sr = q.slam_reliability;
      const fs = q.fusion_stats || {};
      if (!sr || typeof sr !== 'object') {
        return null;
      }
      return {
        trackingConf: typeof sr.mean_tracking_confidence === 'number' ? `${(sr.mean_tracking_confidence * 100).toFixed(0)}%` : 'N/A',
        poseConf: typeof sr.mean_pose_confidence === 'number' ? `${(sr.mean_pose_confidence * 100).toFixed(0)}%` : 'N/A',
        depthConf: typeof sr.mean_depth_evidence_confidence === 'number' ? `${(sr.mean_depth_evidence_confidence * 100).toFixed(0)}%` : 'N/A',
        pureRotFrames: sr.pure_rotation_frames ?? 0,
        lowParFrames: sr.insufficient_parallax_frames ?? 0,
        acceptedObs: sr.accepted_observations ?? 0,
        rejectedObs: sr.rejected_observations ?? 0,
        depthRmsMed: typeof sr.median_depth_fit_rms === 'number' ? sr.median_depth_fit_rms.toFixed(4) : 'N/A',
        depthRmsMean: typeof sr.mean_depth_fit_rms === 'number' ? sr.mean_depth_fit_rms.toFixed(4) : 'N/A',
        voxelSpread: typeof (fs.within_voxel_spread_m ?? fs.mean_voxel_spread_m) === 'number' ? `${(fs.within_voxel_spread_m ?? fs.mean_voxel_spread_m).toFixed(4)} m` : 'N/A',
        crossViewResidual: typeof fs.cross_view_residual_m === 'number' ? `${fs.cross_view_residual_m.toFixed(4)} m` : 'N/A',
        parallaxVoxels: fs.parallax_supported_voxels ?? 'N/A',
        inconsistentFiltered: fs.inconsistent_points_filtered ?? 0
      };
    })(),
    roomEstimation: {
      widthM:
        typeof bounds.width_m === 'number'
          ? bounds.width_m.toFixed(2)
          : typeof bounds.width === 'number'
            ? bounds.width.toFixed(2)
            : bounds.max_x != null && bounds.min_x != null
              ? (bounds.max_x - bounds.min_x).toFixed(2)
              : 'N/A',
      depthM:
        typeof bounds.depth_m === 'number'
          ? bounds.depth_m.toFixed(2)
          : typeof bounds.depth === 'number'
            ? bounds.depth.toFixed(2)
            : bounds.max_z != null && bounds.min_z != null
              ? (bounds.max_z - bounds.min_z).toFixed(2)
              : 'N/A',
      heightM:
        typeof bounds.height_m === 'number'
          ? bounds.height_m.toFixed(2)
          : typeof bounds.height === 'number'
            ? bounds.height.toFixed(2)
            : bounds.max_y != null && bounds.min_y != null
              ? (bounds.max_y - bounds.min_y).toFixed(2)
              : 'N/A',
      cameraConfig: camCfg,
      scaleNote:
        q.scale_note === 'relative_assumed' || q.scale_confidence === null
          ? 'Relative monocular depth (scaled using assumed camera height & depth range; not metric LiDAR).'
          : 'Estimated from reconstruction metadata.'
    },
    warnings
  };
}

/**
 * Render Reconstruction Quality Report data into safe HTML for #recon-report-body.
 */
export function formatReconstructionReportHtml(reportData) {
  const r = reportData || buildReconstructionReportData({});
  const capHtml = r.capture
    ? `
      <div class="recon-report-section">
        <h4>Capture Diagnostics</h4>
        <div class="recon-report-grid">
          <div><span>Resolution</span><strong>${escapeHtml(r.capture.resolution)}</strong></div>
          <div><span>Duration</span><strong>${escapeHtml(r.capture.durationSec)}s</strong></div>
          <div><span>Sampled Frames</span><strong>${escapeHtml(r.capture.frameCount)}</strong></div>
          <div><span>Mean Sharpness</span><strong>${escapeHtml(r.capture.meanSharpness)}</strong></div>
          <div><span>Mean Brightness</span><strong>${escapeHtml(r.capture.meanBrightness)} / 255</strong></div>
          <div><span>Mean Contrast</span><strong>${escapeHtml(r.capture.meanContrast)}</strong></div>
        </div>
      </div>`
    : '';

  const cfg = r.roomEstimation.cameraConfig;
  const cfgText = cfg
    ? `HFOV ${escapeHtml(cfg.hfov_deg)}°, Height ${escapeHtml(cfg.cam_height_m)}m, Pitch ${escapeHtml(cfg.init_pitch_deg)}°, Range ${escapeHtml(cfg.range_m)}m`
    : 'Default / Not reported';

  const warnHtml =
    r.warnings.length > 0
      ? `<ul class="recon-report-warnings">${r.warnings.map((w) => `<li>${escapeHtml(w)}</li>`).join('')}</ul>`
      : '<p class="recon-report-ok">No capture or reconstruction warnings.</p>';

  return `
    ${capHtml}
    <div class="recon-report-section">
      <h4>Camera Tracking</h4>
      <div class="recon-report-grid">
        <div><span>Tracking Rate</span><strong>${escapeHtml(r.tracking.trackingSuccessRate)}</strong></div>
        <div><span>Skipped Frames</span><strong>${escapeHtml(r.tracking.skippedFrames)}</strong></div>
        <div><span>Yaw Coverage</span><strong>${escapeHtml(r.tracking.angularCoverageDeg)}</strong></div>
        <div><span>Pose Consistency</span><strong>${escapeHtml(r.tracking.poseConsistency)}</strong></div>
      </div>
    </div>
    <div class="recon-report-section">
      <h4>Geometry &amp; Surfaces</h4>
      <div class="recon-report-grid">
        <div><span>3D Splats / Points</span><strong>${escapeHtml(r.geometry.splatCount)}</strong></div>
        <div><span>Surface Triangles</span><strong>${escapeHtml(r.geometry.surfaceTriangles)}</strong></div>
        <div><span>Spatial Bin Density</span><strong>${escapeHtml(r.geometry.spatialBinDensityPct)}</strong></div>
        <div><span>Occupied Bins (0.5m)</span><strong>${escapeHtml(r.geometry.occupiedBins)} / ${escapeHtml(r.geometry.totalBboxBins)}</strong></div>
      </div>
    </div>
    <div class="recon-report-section">
      <h4>Geometry Alignment Diagnostics</h4>
      <div class="recon-report-grid">
        <div><span>Floor Status (Est.)</span><strong>${escapeHtml(r.alignment.status)}</strong></div>
        <div><span>Floor Normal (Est.)</span><strong>${escapeHtml(r.alignment.floorNormal)}</strong></div>
        <div><span>Inlier Ratio (Meas.)</span><strong>${escapeHtml(r.alignment.inlierRatio)}</strong></div>
        <div><span>Plane Residual (Meas.)</span><strong>${escapeHtml(r.alignment.rmsResidual)}</strong></div>
        <div><span>Rotation Applied</span><strong>${escapeHtml(r.alignment.appliedRotation)}</strong></div>
        <div><span>Regularization / Walls</span><strong>${escapeHtml(r.alignment.regularizationApplied)} / ${escapeHtml(r.alignment.wallSnapping)}</strong></div>
      </div>
      ${r.alignment.reason ? `<p class="recon-scale-note">${escapeHtml(r.alignment.reason)}</p>` : ''}
    </div>
    ${r.slamReliability ? `
    <div class="recon-report-section">
      <h4>Batch SLAM Reliability &amp; Pose Diagnostics</h4>
      <div class="recon-report-grid">
        <div><span>Tracking / Pose Conf.</span><strong>${escapeHtml(r.slamReliability.trackingConf)} / ${escapeHtml(r.slamReliability.poseConf)}</strong></div>
        <div><span>Depth Evidence Conf.</span><strong>${escapeHtml(r.slamReliability.depthConf)}</strong></div>
        <div><span>Accepted / Rejected Obs.</span><strong>${escapeHtml(r.slamReliability.acceptedObs)} / ${escapeHtml(r.slamReliability.rejectedObs)}</strong></div>
        <div><span>Pure-Rot / Low-Parallax</span><strong>${escapeHtml(r.slamReliability.pureRotFrames)} / ${escapeHtml(r.slamReliability.lowParFrames)}</strong></div>
        <div><span>Depth-Fit RMS (Med/Mean)</span><strong>${escapeHtml(r.slamReliability.depthRmsMed)} / ${escapeHtml(r.slamReliability.depthRmsMean)}</strong></div>
        <div><span>Within-Voxel / Cross-View Res.</span><strong>${escapeHtml(r.slamReliability.voxelSpread)} / ${escapeHtml(r.slamReliability.crossViewResidual)}</strong></div>
        <div><span>Parallax Voxels / Outliers Filt.</span><strong>${escapeHtml(r.slamReliability.parallaxVoxels)} / ${escapeHtml(r.slamReliability.inconsistentFiltered)}</strong></div>
      </div>
    </div>` : ''}
    <div class="recon-report-section">
      <h4>Room Estimation &amp; Scale</h4>
      <div class="recon-report-grid">
        <div><span>Est. Footprint</span><strong>${escapeHtml(r.roomEstimation.widthM)}m × ${escapeHtml(r.roomEstimation.depthM)}m</strong></div>
        <div><span>Est. Height</span><strong>${escapeHtml(r.roomEstimation.heightM)}m</strong></div>
        <div class="recon-report-wide"><span>Camera Config</span><strong>${cfgText}</strong></div>
      </div>
      <p class="recon-scale-note">${escapeHtml(r.roomEstimation.scaleNote)}</p>
    </div>
    <div class="recon-report-section">
      <h4>Warnings</h4>
      ${warnHtml}
    </div>
  `;
}
