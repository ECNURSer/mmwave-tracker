from enum import Enum
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from tracker.filters.ekf import ExtendedKalmanFilter

class TrackState(Enum):
    TENTATIVE = 1
    CONFIRMED = 2
    DELETED = 3

class Track:
    def __init__(self, initial_detection, track_id, ekf_params=None):
        self.id = track_id
        self.state = TrackState.TENTATIVE
        self.age = 0
        self.hits = 0
        self.misses = 0

        # EKF滤波器
        self.ekf = ExtendedKalmanFilter(**(ekf_params or {}))

        # 初始状态
        x, y, z = initial_detection['x'], initial_detection['y'], initial_detection['z']
        v = initial_detection['velocity']
        # 假设初始速度为测量速度方向
        vx = v * x / np.sqrt(x**2 + y**2 + z**2) if np.sqrt(x**2 + y**2 + z**2) > 0 else 0
        vy = v * y / np.sqrt(x**2 + y**2 + z**2) if np.sqrt(x**2 + y**2 + z**2) > 0 else 0
        vz = v * z / np.sqrt(x**2 + y**2 + z**2) if np.sqrt(x**2 + y**2 + z**2) > 0 else 0

        self.state_vector = np.array([x, y, z, vx, vy, vz])
        self.covariance = self.ekf.P

        # 轨迹历史
        self.history = [self.state_vector.copy()]

    def predict(self):
        """预测步骤"""
        self.state_vector, self.covariance = self.ekf.predict(self.state_vector)
        self.age += 1

    def update(self, detection):
        """更新步骤"""
        # 检测已经是极坐标格式，直接使用
        r = detection['range']
        az = detection['azimuth']
        el = detection['elevation']
        v = detection['velocity']

        measurement = np.array([r, az, el, v])

        self.state_vector, self.covariance = self.ekf.update(self.state_vector, self.covariance, measurement)
        self.hits += 1
        self.misses = 0
        self.history.append(self.state_vector.copy())

        # 状态转换
        if self.state == TrackState.TENTATIVE and self.hits >= 3:
            self.state = TrackState.CONFIRMED

    def miss(self):
        """未关联到检测"""
        self.misses += 1
        if self.misses >= 5:  # max_misses
            self.state = TrackState.DELETED

    def get_position(self):
        """获取当前位置"""
        return self.state_vector[:3]

    def get_velocity(self):
        """获取当前速度"""
        return self.state_vector[3:]

    def to_dict(self):
        """转换为字典格式"""
        return {
            'target_id': self.id,
            'x': self.state_vector[0],
            'y': self.state_vector[1],
            'z': self.state_vector[2],
            'vx': self.state_vector[3],
            'vy': self.state_vector[4],
            'vz': self.state_vector[5],
            'confidence': min(1.0, self.hits / (self.hits + self.misses)),
            'age': self.age
        }