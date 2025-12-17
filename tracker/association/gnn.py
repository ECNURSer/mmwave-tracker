import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import mahalanobis

class GNNAssociation:
    def __init__(self, gate_threshold=9.21):  # 门控阈值，对应3sigma
        self.gate_threshold = gate_threshold

    def associate(self, tracks, detections, track_covariances):
        """使用GNN进行数据关联"""
        if not tracks or not detections:
            return [], list(range(len(detections)))

        num_tracks = len(tracks)
        num_dets = len(detections)

        # 构建成本矩阵
        cost_matrix = np.full((num_tracks, num_dets), np.inf)

        for i, track in enumerate(tracks):
            track_state = track.state_vector  # Track对象有state_vector属性
            P = track_covariances[i]

            for j, det in enumerate(detections):
                det_measurement = np.array([det['range'], det['azimuth'], det['elevation'], det['velocity']])

                # 计算马氏距离
                try:
                    mahal_dist = self.mahalanobis_distance(track_state, det_measurement, P)
                    if mahal_dist <= self.gate_threshold:
                        cost_matrix[i, j] = mahal_dist
                except:
                    continue

        # 检查是否有有效关联
        if np.all(cost_matrix == np.inf) or cost_matrix.size == 0 or np.any(np.isnan(cost_matrix)) or np.any(cost_matrix < 0):
            # 没有有效关联或矩阵不可行，所有检测都未关联
            return [], list(range(num_dets))

        # 检查是否有至少一个有限值
        if not np.any(np.isfinite(cost_matrix)):
            return [], list(range(num_dets))

        # 使用匈牙利算法求解分配
        try:
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
        except ValueError:
            # 如果仍然失败，返回无关联
            return [], list(range(num_dets))

        associations = []
        unassociated_detections = list(range(num_dets))

        for r, c in zip(row_ind, col_ind):
            if cost_matrix[r, c] != np.inf:
                associations.append((r, c))  # track_idx, det_idx
                if c in unassociated_detections:
                    unassociated_detections.remove(c)

        return associations, unassociated_detections

    def mahalanobis_distance(self, state, measurement, P):
        """计算马氏距离"""
        # state是笛卡尔坐标 [x,y,z,vx,vy,vz]
        # measurement是极坐标 [range, azimuth, elevation, velocity]

        # 将state转换为极坐标进行比较
        x, y, z, vx, vy, vz = state
        predicted_range = np.sqrt(x**2 + y**2 + z**2)
        predicted_azimuth = np.arctan2(y, x)
        predicted_elevation = np.arctan2(z, np.sqrt(x**2 + y**2))
        predicted_velocity = (x*vx + y*vy + z*vz) / predicted_range if predicted_range > 0 else 0

        predicted_measurement = np.array([predicted_range, predicted_azimuth, predicted_elevation, predicted_velocity])

        # 简化的欧几里得距离计算
        return np.linalg.norm(predicted_measurement - measurement)