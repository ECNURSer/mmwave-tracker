import numpy as np
from scipy.linalg import inv

class ExtendedKalmanFilter:
    def __init__(self, dt=0.1, process_noise=0.1, measurement_noise=0.5):
        self.dt = dt
        # 状态向量: [px, py, pz, vx, vy, vz]
        self.state_dim = 6
        self.measurement_dim = 4  # range, azimuth, elevation, velocity

        # 状态转移矩阵 F
        self.F = np.array([
            [1, 0, 0, dt, 0, 0],
            [0, 1, 0, 0, dt, 0],
            [0, 0, 1, 0, 0, dt],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1]
        ])

        # 过程噪声协方差 Q
        self.Q = process_noise * np.eye(self.state_dim)

        # 测量噪声协方差 R
        self.R = measurement_noise * np.eye(self.measurement_dim)

        # 初始协方差 P
        self.P = np.eye(self.state_dim)

    def predict(self, state):
        """预测步骤"""
        # 状态预测
        state_pred = self.F @ state

        # 协方差预测
        P_pred = self.F @ self.P @ self.F.T + self.Q

        return state_pred, P_pred

    def update(self, state_pred, P_pred, measurement):
        """更新步骤"""
        # 测量函数 h 和雅可比矩阵 H
        h, H = self.measurement_function_and_jacobian(state_pred)

        # 卡尔曼增益
        S = H @ P_pred @ H.T + self.R
        K = P_pred @ H.T @ inv(S)

        # 状态更新
        innovation = measurement - h
        state_updated = state_pred + K @ innovation

        # 协方差更新
        I = np.eye(self.state_dim)
        P_updated = (I - K @ H) @ P_pred

        return state_updated, P_updated

    def measurement_function_and_jacobian(self, state):
        """测量函数和雅可比矩阵"""
        px, py, pz, vx, vy, vz = state
        r = np.sqrt(px**2 + py**2 + pz**2)
        az = np.arctan2(py, px)
        el = np.arctan2(pz, np.sqrt(px**2 + py**2))
        v = (px*vx + py*vy + pz*vz) / r

        h = np.array([r, az, el, v])

        # 雅可比矩阵 H
        dr_dpx = px / r
        dr_dpy = py / r
        dr_dpz = pz / r

        daz_dpx = -py / (px**2 + py**2)
        daz_dpy = px / (px**2 + py**2)

        rho = np.sqrt(px**2 + py**2)
        del_dpx = -px * pz / (r**2 * rho)
        del_dpy = -py * pz / (r**2 * rho)
        del_dpz = rho / r**2

        dv_dpx = (vx * r - px * (px*vx + py*vy + pz*vz)/r) / r**2
        dv_dpy = (vy * r - py * (px*vx + py*vy + pz*vz)/r) / r**2
        dv_dpz = (vz * r - pz * (px*vx + py*vy + pz*vz)/r) / r**2
        dv_dvx = px / r
        dv_dvy = py / r
        dv_dvz = pz / r

        H = np.array([
            [dr_dpx, dr_dpy, dr_dpz, 0, 0, 0],
            [daz_dpx, daz_dpy, 0, 0, 0, 0],
            [del_dpx, del_dpy, del_dpz, 0, 0, 0],
            [dv_dpx, dv_dpy, dv_dpz, dv_dvx, dv_dvy, dv_dvz]
        ])

        return h, H