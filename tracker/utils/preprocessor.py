import numpy as np

class Preprocessor:
    def __init__(self, snr_threshold=10, range_min=1, range_max=50, velocity_min=-10, velocity_max=10):
        self.snr_threshold = snr_threshold
        self.range_min = range_min
        self.range_max = range_max
        self.velocity_min = velocity_min
        self.velocity_max = velocity_max

    def polar_to_cartesian(self, detections):
        """将极坐标转换为笛卡尔坐标"""
        processed = []
        for det in detections:
            r = det['range']
            az = det['azimuth']
            el = det['elevation']
            x = r * np.cos(el) * np.cos(az)
            y = r * np.cos(el) * np.sin(az)
            z = r * np.sin(el)
            processed.append({
                'x': x,
                'y': y,
                'z': z,
                'velocity': det['velocity'],
                'snr': det['snr']
            })
        return processed

    def filter_detections(self, detections):
        """过滤检测点"""
        filtered = []
        for det in detections:
            if (det['snr'] >= self.snr_threshold and
                self.range_min <= det['range'] <= self.range_max and
                self.velocity_min <= det['velocity'] <= self.velocity_max):
                filtered.append(det)
        return filtered

    def process(self, detections):
        """完整预处理流程"""
        cartesian = self.polar_to_cartesian(detections)
        filtered = self.filter_detections(cartesian)
        return filtered