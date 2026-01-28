import numpy as np

from tracker.utils.geometry import polar_to_cartesian


class Preprocessor:
    def __init__(
        self,
        snr_threshold=10.0,
        range_min=0.5,
        range_max=80.0,
        velocity_min=-20.0,
        velocity_max=20.0,
    ):
        self.snr_threshold = snr_threshold
        self.range_min = range_min
        self.range_max = range_max
        self.velocity_min = velocity_min
        self.velocity_max = velocity_max

    def filter_detections(self, detections):
        filtered = []
        for det in detections:
            if det.get("snr", 0.0) < self.snr_threshold:
                continue
            r = det.get("range")
            v = det.get("velocity")
            if r is None or v is None:
                continue
            if not (self.range_min <= r <= self.range_max):
                continue
            if not (self.velocity_min <= v <= self.velocity_max):
                continue
            filtered.append(det)
        return filtered

    def add_cartesian(self, detections):
        enriched = []
        for det in detections:
            r = det["range"]
            az = det["azimuth"]
            el = det["elevation"]
            x, y, z = polar_to_cartesian(r, az, el)
            enriched.append({
                **det,
                "x": x,
                "y": y,
                "z": z,
            })
        return enriched