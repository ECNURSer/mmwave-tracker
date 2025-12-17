# Main tracker module

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from tracker.utils.preprocessor import Preprocessor
from tracker.association.gnn import GNNAssociation
from tracker.track.track import Track, TrackState

class MultiTargetTracker:
    def __init__(self, preprocessor_params=None, association_params=None, track_params=None):
        self.preprocessor = Preprocessor(**(preprocessor_params or {}))
        self.associator = GNNAssociation(**(association_params or {}))
        self.tracks = []
        self.next_track_id = 0
        self.track_params = track_params or {}

    def process_frame(self, raw_detections):
        """处理一帧检测数据"""
        # 预处理：过滤检测点
        filtered_detections = self.preprocessor.filter_detections(raw_detections)

        # 预测所有轨迹
        active_tracks = [t for t in self.tracks if t.state != TrackState.DELETED]
        for track in active_tracks:
            track.predict()

        # 数据关联 (使用极坐标检测点)
        track_states = [t.state_vector for t in active_tracks]
        track_covariances = [t.covariance for t in active_tracks]
        associations, unassociated_dets = self.associator.associate(active_tracks, filtered_detections, track_covariances)

        # 坐标转换 (用于创建新轨迹)
        cartesian_detections = self.preprocessor.polar_to_cartesian(filtered_detections)

        # 更新关联的轨迹
        associated_track_indices = set()
        for track_idx, det_idx in associations:
            track = active_tracks[track_idx]
            detection = filtered_detections[det_idx]  # 使用极坐标检测点更新
            track.update(detection)
            associated_track_indices.add(track_idx)

        # 未关联的轨迹标记为miss
        for i, track in enumerate(active_tracks):
            if i not in associated_track_indices:
                track.miss()

        # 为未关联的检测创建新轨迹
        for det_idx in unassociated_dets:
            detection = cartesian_detections[det_idx]  # 使用笛卡尔坐标创建轨迹
            new_track = Track(detection, self.next_track_id, self.track_params)
            self.tracks.append(new_track)
            self.next_track_id += 1

        # 清理删除的轨迹
        self.tracks = [t for t in self.tracks if t.state != TrackState.DELETED]

        # 返回确认的目标
        confirmed_tracks = [t for t in self.tracks if t.state == TrackState.CONFIRMED]
        return [t.to_dict() for t in confirmed_tracks]

# 为了兼容之前的代码，保留简单版本
class Tracker(MultiTargetTracker):
    pass