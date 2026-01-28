from enum import Enum
import numpy as np

from tracker.filters.ekf import ExtendedKalmanFilter
from tracker.utils.geometry import polar_to_cartesian, radial_velocity_to_cartesian


class TrackState(Enum):
    TENTATIVE = 1
    CONFIRMED = 2
    DELETED = 3


class Track:
    def __init__(self, initial_detection, track_id, ekf_params=None, track_params=None):
        self.id = track_id
        self.state = TrackState.TENTATIVE
        self.age = 0
        self.hits = 0
        self.misses = 0

        track_params = track_params or {}
        self.confirm_hits = int(track_params.get("confirm_hits", 3))
        self.max_misses = int(track_params.get("max_misses", 8))
        self.max_history = int(track_params.get("max_history", 100))

        self.ekf = ExtendedKalmanFilter(**(ekf_params or {}))

        r = initial_detection["range"]
        az = initial_detection["azimuth"]
        el = initial_detection["elevation"]
        vr = initial_detection["velocity"]

        x, y, z = polar_to_cartesian(r, az, el)
        vx, vy, vz = radial_velocity_to_cartesian(vr, az, el)

        self.state_vector = np.array([x, y, z, vx, vy, vz], dtype=float)
        self.covariance = np.eye(6)
        self.history = [self.state_vector[:3].copy()]

    def predict(self):
        self.state_vector, self.covariance = self.ekf.predict(self.state_vector, self.covariance)
        self.age += 1
        self._append_history()

    def update(self, detection):
        measurement = np.array([
            detection["range"],
            detection["azimuth"],
            detection["elevation"],
            detection["velocity"],
        ])
        self.state_vector, self.covariance = self.ekf.update(
            self.state_vector,
            self.covariance,
            measurement,
        )
        self.hits += 1
        self.misses = 0
        self._append_history()

        if self.state == TrackState.TENTATIVE and self.hits >= self.confirm_hits:
            self.state = TrackState.CONFIRMED

    def miss(self):
        self.misses += 1
        if self.misses >= self.max_misses:
            self.state = TrackState.DELETED

    def predict_measurement(self):
        z_pred, _, S = self.ekf.predict_measurement(self.state_vector, self.covariance)
        return z_pred, S

    def _append_history(self):
        self.history.append(self.state_vector[:3].copy())
        if len(self.history) > self.max_history:
            self.history.pop(0)

    def to_dict(self):
        return {
            "target_id": self.id,
            "x": float(self.state_vector[0]),
            "y": float(self.state_vector[1]),
            "z": float(self.state_vector[2]),
            "vx": float(self.state_vector[3]),
            "vy": float(self.state_vector[4]),
            "vz": float(self.state_vector[5]),
            "age": int(self.age),
            "hits": int(self.hits),
            "misses": int(self.misses),
            "state": self.state.name,
            "history": [pos.tolist() for pos in self.history],
        }