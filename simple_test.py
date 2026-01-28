#!/usr/bin/env python3
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from data.data_loader import DataLoader
from tracker.tracker import MultiTargetTracker


def simple_test():
    tracker = MultiTargetTracker()
    data_loader = DataLoader("data/test_data.csv")

    frame = data_loader.next_frame()
    result = tracker.process_frame(frame)

    confirmed = result["confirmed"]
    print(f"Processed detections: {len(frame)}")
    print(f"Confirmed tracks: {len(confirmed)}")
    for track in confirmed:
        print(
            f"ID={track['target_id']} pos=({track['x']:.2f}, {track['y']:.2f}, {track['z']:.2f})"
        )


if __name__ == "__main__":
    simple_test()