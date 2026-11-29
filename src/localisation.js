/**
 * Namma Space - Localisation Interface (`src/localisation.js`)
 * Separates simulated / user-controlled player position from future real-time sensor tracking.
 */

export class LocalisationManager {
  constructor(initialPos = { x: 0, y: 1.55, z: 0 }) {
    this.mode = 'simulated'; // 'simulated' | 'user_controlled' | 'sensor_stream'
    this.isRealTracking = false;
    this.position = { ...initialPos };
    this.yaw = 0;
    this.confidence = null;
    this._listeners = new Set();
  }

  onUpdate(cb) {
    this._listeners.add(cb);
    return () => this._listeners.delete(cb);
  }

  setSimulatedPosition(x, y, z, yaw = this.yaw) {
    this.mode = 'simulated';
    this.isRealTracking = false;
    this.position = { x, y, z };
    this.yaw = yaw;
    this._emit();
  }

  /**
   * Future plug-in point for WebXR / ARCore / VIO sensor pose updates.
   */
  ingestSensorPose({ x, y, z, yaw, confidence = 0.0 }) {
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return false;
    this.mode = 'sensor_stream';
    this.isRealTracking = true;
    this.position = { x, y, z };
    this.yaw = yaw;
    this.confidence = confidence;
    this._emit();
    return true;
  }

  getStatusLabel() {
    return this.isRealTracking ? 'Sensor Tracking' : 'Simulated Position';
  }

  _emit() {
    for (const cb of this._listeners) cb(this);
  }
}
