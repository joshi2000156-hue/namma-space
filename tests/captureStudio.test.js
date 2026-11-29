import test from 'node:test';
import assert from 'node:assert/strict';
import {
  DEFAULT_SCAN_SETTINGS,
  validateScanSettings,
  loadScanSettings,
  saveScanSettings,
  analyzeFrameCaptureDiagnostics,
  summarizeCaptureDiagnostics,
  buildReconstructionReportData,
  formatReconstructionReportHtml
} from '../src/captureStudio.js';

function makeCheckerboardRgba(w, h, dark = 20, light = 220) {
  const buf = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const v = (x + y) % 2 === 0 ? dark : light;
      const i = (y * w + x) * 4;
      buf[i] = v;
      buf[i + 1] = v;
      buf[i + 2] = v;
      buf[i + 3] = 255;
    }
  }
  return buf;
}

function makeFlatRgba(w, h, val) {
  const buf = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    const idx = i * 4;
    buf[idx] = val;
    buf[idx + 1] = val;
    buf[idx + 2] = val;
    buf[idx + 3] = 255;
  }
  return buf;
}

test('validateScanSettings accepts defaults and rejects out-of-range values', () => {
  const ok = validateScanSettings(DEFAULT_SCAN_SETTINGS);
  assert.equal(ok.valid, true);
  assert.equal(ok.normalized.hfov_deg, 62);
  assert.equal(ok.normalized.cam_height_m, 1.4);
  assert.equal(ok.normalized.init_pitch_deg, 14);
  assert.equal(ok.normalized.range_m, 3.2);

  const bad = validateScanSettings({
    profile: 'custom',
    hfov_deg: 170,
    cam_height_m: 0.1,
    init_pitch_deg: 80,
    range_m: 15
  });
  assert.equal(bad.valid, false);
  assert.equal(bad.errors.length, 4);
});

test('saveScanSettings and loadScanSettings round-trip with storage', () => {
  const store = new Map();
  const mockStorage = {
    getItem: (k) => (store.has(k) ? store.get(k) : null),
    setItem: (k, v) => store.set(k, v)
  };
  const saved = saveScanSettings(
    { profile: 'custom', hfov_deg: 75, cam_height_m: 1.55, init_pitch_deg: 8, range_m: 4.0 },
    mockStorage
  );
  assert.equal(saved.valid, true);
  const loaded = loadScanSettings(mockStorage);
  assert.equal(loaded.profile, 'custom');
  assert.equal(loaded.hfov_deg, 75);
  assert.equal(loaded.cam_height_m, 1.55);
  assert.equal(loaded.init_pitch_deg, 8);
  assert.equal(loaded.range_m, 4.0);
});

test('analyzeFrameCaptureDiagnostics distinguishes sharp textured frames from dark/blurry flat frames', () => {
  const sharp = analyzeFrameCaptureDiagnostics(makeCheckerboardRgba(32, 32), 32, 32);
  const darkFlat = analyzeFrameCaptureDiagnostics(makeFlatRgba(32, 32, 12), 32, 32, sharp.lumaArray);

  assert.ok(sharp.sharpness > 1000, `expected high Laplacian variance, got ${sharp.sharpness}`);
  assert.ok(sharp.contrast > 50);
  assert.equal(darkFlat.sharpness, 0);
  assert.equal(darkFlat.brightness, 12);
  assert.ok(darkFlat.frameDiff !== null && darkFlat.frameDiff > 50);
});

test('summarizeCaptureDiagnostics flags dark, blurry, low-texture, short, and low-res captures', () => {
  const summary = summarizeCaptureDiagnostics(
    [
      { sharpness: 8, brightness: 18, contrast: 5, frameDiff: null },
      { sharpness: 10, brightness: 19, contrast: 6, frameDiff: 0.5 }
    ],
    { durationSec: 2.0, width: 240, height: 180 }
  );
  const codes = new Set(summary.warnings.map((w) => w.code));
  assert.ok(codes.has('short_duration'));
  assert.ok(codes.has('low_resolution'));
  assert.ok(codes.has('dark_video'));
  assert.ok(codes.has('motion_blur'));
  assert.ok(codes.has('low_texture'));
  assert.ok(codes.has('redundant_frames'));
});

test('buildReconstructionReportData and formatReconstructionReportHtml omit fake 3D accuracy % and note relative scale', () => {
  const report = buildReconstructionReportData(
    {
      room_bounds: { width: 4.5, depth: 3.8, height: 2.6 },
      camera_config: { hfov_deg: 72, cam_height_m: 1.5, init_pitch_deg: 10, range_m: 3.5 },
      quality: {
        tracking_success_rate: 0.92,
        tracking_skipped_frames: 2,
        angular_coverage_deg: 145.4,
        pose_consistency: 'good',
        spatial_bin_density_pct: 64.2,
        occupied_spatial_bins: 45,
        total_bbox_bins: 70,
        surface_triangle_count: 1200,
        scale_confidence: null,
        scale_note: 'relative_assumed',
        warnings: ['Sparse ceiling observations']
      },
      splat_count: 3400
    },
    {
      width: 1280,
      height: 720,
      durationSec: 12.0,
      frameCount: 36,
      meanSharpness: 142.5,
      meanBrightness: 118.0,
      meanContrast: 44.2,
      warnings: []
    }
  );

  assert.equal(report.tracking.trackingSuccessRate, '92%');
  assert.equal(report.geometry.spatialBinDensityPct, '64.2%');
  assert.ok(report.roomEstimation.scaleNote.toLowerCase().includes('relative'));

  const html = formatReconstructionReportHtml(report);
  assert.ok(html.includes('64.2%'));
  assert.ok(html.includes('HFOV 72°'));
  assert.ok(!/3d accuracy/i.test(html));
});
