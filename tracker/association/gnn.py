import numpy as np

from tracker.utils.geometry import wrap_angle


class GNNAssociation:
    def __init__(self, gate_threshold=9.49):
        self.gate_threshold = gate_threshold

    def associate(self, tracks, detections):
        if not tracks or not detections:
            return [], list(range(len(detections)))

        num_tracks = len(tracks)
        num_dets = len(detections)
        cost_matrix = np.full((num_tracks, num_dets), np.inf)

        for i, track in enumerate(tracks):
            z_pred, S = track.predict_measurement()
            try:
                S_inv = np.linalg.inv(S)
            except np.linalg.LinAlgError:
                S_inv = np.linalg.pinv(S)

            for j, det in enumerate(detections):
                measurement = np.array([
                    det["range"],
                    det["azimuth"],
                    det["elevation"],
                    det["velocity"],
                ])
                innovation = measurement - z_pred
                innovation[1] = wrap_angle(innovation[1])
                innovation[2] = wrap_angle(innovation[2])
                d2 = float(innovation.T @ S_inv @ innovation)
                if d2 <= self.gate_threshold:
                    cost_matrix[i, j] = d2

        if not np.any(np.isfinite(cost_matrix)):
            return [], list(range(num_dets))

        from scipy.optimize import linear_sum_assignment

        try:
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
        except ValueError:
            return [], list(range(num_dets))

        associations = []
        unassociated_detections = list(range(num_dets))
        for r, c in zip(row_ind, col_ind):
            if np.isfinite(cost_matrix[r, c]):
                associations.append((r, c))
                if c in unassociated_detections:
                    unassociated_detections.remove(c)

        return associations, unassociated_detections