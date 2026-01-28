#!/usr/bin/env python3
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from data.data_loader import DataLoader
from tracker.tracker import MultiTargetTracker


def test_tracker():
    tracker = MultiTargetTracker()
    data_loader = DataLoader("data/test_data.csv")

    total_tracks = 0
    for frame_idx in range(min(10, len(data_loader.get_all_frames()))):
        frame = data_loader.next_frame()
        result = tracker.process_frame(frame)
        confirmed = result["confirmed"]
        total_tracks += len(confirmed)
        print(f"Frame {frame_idx + 1}: detections={len(frame)} tracks={len(confirmed)}")

        for track in confirmed[:2]:
            print(
                f"  ID={track['target_id']} pos=({track['x']:.2f}, {track['y']:.2f}, {track['z']:.2f})"
            )

    avg_tracks = total_tracks / max(1, min(10, len(data_loader.get_all_frames())))
    print(f"Average confirmed tracks per frame: {avg_tracks:.2f}")


if __name__ == "__main__":
    test_tracker()