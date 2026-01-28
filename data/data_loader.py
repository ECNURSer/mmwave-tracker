import csv


class DataLoader:
    def __init__(self, file_path=None, frame_size=100):
        self.file_path = file_path
        self.frame_size = frame_size
        self.frames = []
        self.frame_idx = 0
        if file_path:
            self.load_csv(file_path)

    def load_csv(self, file_path):
        self.file_path = file_path
        self.frames = []
        self.frame_idx = 0

        rows = []
        with open(file_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                frame = row.get("frame")
                if frame is not None and frame != "":
                    frame = int(frame)
                detection = {
                    "frame": frame,
                    "beam_id": int(row.get("beam_id", 0)),
                    "range": float(row["range"]),
                    "velocity": float(row["velocity"]),
                    "azimuth": float(row["azimuth"]),
                    "elevation": float(row["elevation"]),
                    "snr": float(row.get("snr", row.get("SNR", 0.0))),
                }
                rows.append(detection)

        if any(row.get("frame") is not None for row in rows):
            by_frame = {}
            for row in rows:
                by_frame.setdefault(row["frame"], []).append(row)
            self.frames = [by_frame[key] for key in sorted(by_frame.keys())]
        else:
            for i in range(0, len(rows), self.frame_size):
                self.frames.append(rows[i : i + self.frame_size])

    def get_all_frames(self):
        return self.frames

    def reset(self):
        self.frame_idx = 0

    def next_frame(self):
        if not self.frames:
            return []
        frame = self.frames[self.frame_idx]
        self.frame_idx = (self.frame_idx + 1) % len(self.frames)
        return frame