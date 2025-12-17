import csv
import numpy as np

class DataLoader:
    def __init__(self, file_path=None):
        self.file_path = file_path
        self.data = []
        if file_path:
            self.load_csv(file_path)

    def load_csv(self, file_path):
        """从CSV文件加载检测数据"""
        self.data = []
        with open(file_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                detection = {
                    'beam_id': int(row['beam_id']),
                    'range': float(row['range']),
                    'velocity': float(row['velocity']),
                    'azimuth': float(row['azimuth']),
                    'elevation': float(row['elevation']),
                    'snr': float(row['SNR'])
                }
                self.data.append(detection)

    def get_frame(self, frame_idx):
        """获取指定帧的数据"""
        # 假设CSV按帧组织，这里简化返回所有数据作为一帧
        return self.data

    def get_all_frames(self):
        """获取所有帧数据"""
        # 将数据按每100个点分为一帧
        frames = []
        frame_size = 100
        for i in range(0, len(self.data), frame_size):
            frame = self.data[i:i + frame_size]
            frames.append(frame)
        return frames