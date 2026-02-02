import csv
import math
import numpy as np

from tracker.utils.geometry import cartesian_to_polar, wrap_angle


class DroneSimulator:
    def __init__(
        self,
        num_targets=5,
        dt=0.1,
        seed=None,
        area_xy=80.0,
        area_z=30.0,
        min_alt=5.0,
        speed_min=2.0,
        speed_max=12.0,
        turn_rate_max=0.6,
        turn_rate_noise=0.08,
        accel_noise=1.2,
        vz_max=1.5,
        vertical_accel_noise=0.4,
        boundary_margin=12.0,
        boundary_gain=0.6,
        range_noise=0.2,
        azimuth_noise=0.01,
        elevation_noise=0.01,
        velocity_noise=0.2,
        snr_base=50,  #30.0
        snr_jitter=0.5,  #1.5
        clutter_rate=0,
        beams=8,
    ):
        self.dt = float(dt)
        self.rng = np.random.default_rng(seed)
        self.area_xy = float(area_xy)
        self.area_z = float(area_z)
        self.min_alt = float(min_alt)
        self.speed_min = float(speed_min)
        self.speed_max = float(speed_max)
        self.turn_rate_max = float(turn_rate_max)
        self.turn_rate_noise = float(turn_rate_noise)
        self.accel_noise = float(accel_noise)
        self.vz_max = float(vz_max)
        self.vertical_accel_noise = float(vertical_accel_noise)
        self.boundary_margin = float(boundary_margin)
        self.boundary_gain = float(boundary_gain)
        self.range_noise = float(range_noise)
        self.azimuth_noise = float(azimuth_noise)
        self.elevation_noise = float(elevation_noise)
        self.velocity_noise = float(velocity_noise)
        self.snr_base = float(snr_base)
        self.snr_jitter = float(snr_jitter)
        self.clutter_rate = int(clutter_rate)
        self.beams = int(beams)

        self.targets = []
        self._init_targets(num_targets)

    def _init_targets(self, num_targets):
        self.targets = []
        for _ in range(num_targets):
            pos = self.rng.uniform(
                [-0.6 * self.area_xy, -0.6 * self.area_xy, self.min_alt + 2.0],
                [0.6 * self.area_xy, 0.6 * self.area_xy, self.area_z - 2.0],
            )
            heading = self.rng.uniform(-math.pi, math.pi)
            speed = self.rng.uniform(self.speed_min, self.speed_max)
            turn_rate = self.rng.uniform(-0.2, 0.2)
            vz = self.rng.uniform(-0.4, 0.4)

            vel = np.array(
                [
                    speed * math.cos(heading),
                    speed * math.sin(heading),
                    vz,
                ],
                dtype=float,
            )

            self.targets.append(
                {
                    "pos": pos,
                    "vel": vel,
                    "heading": heading,
                    "speed": speed,
                    "turn_rate": turn_rate,
                    "vz": vz,
                }
            )

    def _apply_boundary_steer(self, target):
        pos = target["pos"]
        heading = target["heading"]
        margin = self.boundary_margin
        if abs(pos[0]) > self.area_xy - margin or abs(pos[1]) > self.area_xy - margin:
            desired = math.atan2(-pos[1], -pos[0])
            heading_error = wrap_angle(desired - heading)
            target["turn_rate"] += heading_error * self.boundary_gain
            target["turn_rate"] = np.clip(
                target["turn_rate"],
                -self.turn_rate_max,
                self.turn_rate_max,
            )

    def step(self):
        for target in self.targets:
            target["turn_rate"] += self.rng.normal(0.0, self.turn_rate_noise) * self.dt
            target["turn_rate"] = np.clip(
                target["turn_rate"],
                -self.turn_rate_max,
                self.turn_rate_max,
            )

            target["speed"] += self.rng.normal(0.0, self.accel_noise) * self.dt
            target["speed"] = np.clip(target["speed"], self.speed_min, self.speed_max)

            target["vz"] += self.rng.normal(0.0, self.vertical_accel_noise) * self.dt
            target["vz"] = np.clip(target["vz"], -self.vz_max, self.vz_max)

            self._apply_boundary_steer(target)

            target["heading"] = wrap_angle(target["heading"] + target["turn_rate"] * self.dt)

            vx = target["speed"] * math.cos(target["heading"])
            vy = target["speed"] * math.sin(target["heading"])
            vz = target["vz"]

            target["vel"] = np.array([vx, vy, vz], dtype=float)
            target["pos"] = target["pos"] + target["vel"] * self.dt

            if target["pos"][2] < self.min_alt:
                target["pos"][2] = self.min_alt
                target["vz"] = abs(target["vz"])
            elif target["pos"][2] > self.area_z:
                target["pos"][2] = self.area_z
                target["vz"] = -abs(target["vz"])

            if abs(target["pos"][0]) > self.area_xy:
                target["pos"][0] = math.copysign(self.area_xy, target["pos"][0])
                target["heading"] = wrap_angle(target["heading"] + math.pi * 0.6)
            if abs(target["pos"][1]) > self.area_xy:
                target["pos"][1] = math.copysign(self.area_xy, target["pos"][1])
                target["heading"] = wrap_angle(target["heading"] + math.pi * 0.6)

    def _beam_from_angles(self, azimuth):
        if self.beams <= 1:
            return 0
        az_norm = (azimuth + math.pi) / (2 * math.pi)
        beam = int(az_norm * self.beams)
        return max(0, min(self.beams - 1, beam))

    def _measure_target(self, pos, vel):
        r, az, el, vr = cartesian_to_polar(pos[0], pos[1], pos[2], vel[0], vel[1], vel[2])

        r_meas = r + self.rng.normal(0.0, self.range_noise)
        az_meas = az + self.rng.normal(0.0, self.azimuth_noise)
        el_meas = el + self.rng.normal(0.0, self.elevation_noise)
        vr_meas = vr + self.rng.normal(0.0, self.velocity_noise)

        snr = self.snr_base - 20 * math.log10(max(r_meas, 1.0)) + self.rng.normal(0.0, self.snr_jitter)
        beam_id = self._beam_from_angles(az_meas)

        return {
            "beam_id": beam_id,
            "range": float(r_meas),
            "velocity": float(vr_meas),
            "azimuth": float(az_meas),
            "elevation": float(el_meas),
            "snr": float(snr),
        }

    def _clutter_detection(self):
        r = self.rng.uniform(8.0, self.area_xy)
        az = self.rng.uniform(-math.pi, math.pi)
        el = self.rng.uniform(-0.35, 0.35)
        vr = self.rng.uniform(-4.0, 4.0)
        snr = self.rng.uniform(6.0, 12.0)
        beam_id = self._beam_from_angles(az)
        return {
            "beam_id": beam_id,
            "range": float(r),
            "velocity": float(vr),
            "azimuth": float(az),
            "elevation": float(el),
            "snr": float(snr),
        }

    def next_frame(self):
        self.step()
        detections = []
        for target in self.targets:
            detections.append(self._measure_target(target["pos"], target["vel"]))

        for _ in range(self.clutter_rate):
            detections.append(self._clutter_detection())
        return detections

    def generate_frames(self, num_frames):
        for _ in range(num_frames):
            yield self.next_frame()

    def to_csv(self, file_path, num_frames=200):
        with open(file_path, "w", newline="") as csvfile:
            fieldnames = ["frame", "beam_id", "range", "velocity", "azimuth", "elevation", "snr"]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            for frame_idx, frame in enumerate(self.generate_frames(num_frames)):
                for det in frame:
                    writer.writerow(
                        {
                            "frame": frame_idx,
                            "beam_id": det["beam_id"],
                            "range": f"{det['range']:.3f}",
                            "velocity": f"{det['velocity']:.3f}",
                            "azimuth": f"{det['azimuth']:.6f}",
                            "elevation": f"{det['elevation']:.6f}",
                            "snr": f"{det['snr']:.2f}",
                        }
                    )


def write_sample_csv(file_path, num_frames=200, num_targets=5):
    simulator = DroneSimulator(num_targets=num_targets)
    simulator.to_csv(file_path, num_frames=num_frames)