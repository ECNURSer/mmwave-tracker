import numpy as np

from tracker.utils.geometry import cartesian_to_polar, wrap_angle


class ExtendedKalmanFilter:
    def __init__(self, dt=0.1, process_noise=0.5, measurement_noise=None):
        self.dt = dt
        self.state_dim = 6
        self.measurement_dim = 4  # range, azimuth, elevation, radial velocity

        self.F = np.array([
            [1, 0, 0, dt, 0, 0],
            [0, 1, 0, 0, dt, 0],
            [0, 0, 1, 0, 0, dt],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1],
        ])

        self.Q = process_noise * np.eye(self.state_dim)

        if measurement_noise is None:
            measurement_noise = [0.5, 0.02, 0.02, 0.5]
        if isinstance(measurement_noise, dict):
            measurement_noise = [
                measurement_noise.get("range", 0.5),
                measurement_noise.get("azimuth", 0.02),
                measurement_noise.get("elevation", 0.02),
                measurement_noise.get("velocity", 0.5),
            ]
        if np.isscalar(measurement_noise):
            self.R = float(measurement_noise) * np.eye(self.measurement_dim)
        else:
            self.R = np.diag(np.array(measurement_noise, dtype=float))

    def predict(self, state, covariance):
        state_pred = self.F @ state
        P_pred = self.F @ covariance @ self.F.T + self.Q
        return state_pred, P_pred

    def update(self, state_pred, P_pred, measurement):
        z_pred, H, S = self.predict_measurement(state_pred, P_pred)
        try:
            S_inv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            S_inv = np.linalg.pinv(S)
        K = P_pred @ H.T @ S_inv

        innovation = measurement - z_pred
        innovation[1] = wrap_angle(innovation[1])
        innovation[2] = wrap_angle(innovation[2])

        state_updated = state_pred + K @ innovation
        I = np.eye(self.state_dim)
        P_updated = (I - K @ H) @ P_pred
        return state_updated, P_updated

    def predict_measurement(self, state, covariance):
        h, H = self.measurement_function_and_jacobian(state)
        S = H @ covariance @ H.T + self.R
        return h, H, S

    def measurement_function_and_jacobian(self, state):
        px, py, pz, vx, vy, vz = state
        r, az, el, vr = cartesian_to_polar(px, py, pz, vx, vy, vz)
        h = np.array([r, az, el, vr])

        eps = 1e-6
        r_safe = max(r, eps)
        rho_sq = max(px * px + py * py, eps)
        rho = np.sqrt(rho_sq)
        r_sq = r_safe * r_safe
        r_cu = r_sq * r_safe

        dr_dpx = px / r_safe
        dr_dpy = py / r_safe
        dr_dpz = pz / r_safe

        daz_dpx = -py / rho_sq
        daz_dpy = px / rho_sq

        del_dpx = -px * pz / (r_sq * rho)
        del_dpy = -py * pz / (r_sq * rho)
        del_dpz = rho / r_sq

        vr_num = px * vx + py * vy + pz * vz
        dv_dpx = (vx * r_sq - vr_num * px) / r_cu
        dv_dpy = (vy * r_sq - vr_num * py) / r_cu
        dv_dpz = (vz * r_sq - vr_num * pz) / r_cu
        dv_dvx = px / r_safe
        dv_dvy = py / r_safe
        dv_dvz = pz / r_safe

        H = np.array([
            [dr_dpx, dr_dpy, dr_dpz, 0, 0, 0],
            [daz_dpx, daz_dpy, 0, 0, 0, 0],
            [del_dpx, del_dpy, del_dpz, 0, 0, 0],
            [dv_dpx, dv_dpy, dv_dpz, dv_dvx, dv_dvy, dv_dvz],
        ])

        return h, H