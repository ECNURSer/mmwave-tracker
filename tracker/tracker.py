import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from tracker.utils.preprocessor import Preprocessor
from tracker.association.gnn import GNNAssociation
from tracker.track.track import Track, TrackState


class MultiTargetTracker:
    def __init__(self, preprocessor_params=None, association_params=None, track_params=None, ekf_params=None):
        self.preprocessor = Preprocessor(**(preprocessor_params or {}))
        self.associator = GNNAssociation(**(association_params or {}))
        self.tracks = []
        self.next_track_id = 0
        self.track_params = track_params or {}
        self.ekf_params = ekf_params or {}

    def process_frame(self, raw_detections):
        filtered = self.preprocessor.filter_detections(raw_detections)
        cartesian = self.preprocessor.add_cartesian(filtered)

        active_tracks = [t for t in self.tracks if t.state != TrackState.DELETED]
        for track in active_tracks:
            track.predict()

        associations, unassociated_dets = self.associator.associate(active_tracks, filtered)

        associated_track_indices = set()
        for track_idx, det_idx in associations:
            track = active_tracks[track_idx]
            detection = filtered[det_idx]
            track.update(detection)
            associated_track_indices.add(track_idx)

        for i, track in enumerate(active_tracks):
            if i not in associated_track_indices:
                track.miss()

        for det_idx in unassociated_dets:
            detection = filtered[det_idx]
            new_track = Track(detection, self.next_track_id, ekf_params=self.ekf_params, track_params=self.track_params)
            self.tracks.append(new_track)
            self.next_track_id += 1

        self.tracks = [t for t in self.tracks if t.state != TrackState.DELETED]

        confirmed = [t for t in self.tracks if t.state == TrackState.CONFIRMED]
        tentative = [t for t in self.tracks if t.state == TrackState.TENTATIVE]
        return {
            "confirmed": [t.to_dict() for t in confirmed],
            "tentative": [t.to_dict() for t in tentative],
            "all": [t.to_dict() for t in self.tracks],
            "detections_cartesian": cartesian,
        }


class Tracker(MultiTargetTracker):
    pass