import csv
import numpy as np
import random

def generate_radar_data(num_frames=10, points_per_frame=50, filename='test_data.csv'):
    """生成毫米波雷达测试数据"""
    with open(filename, 'w', newline='') as csvfile:
        fieldnames = ['beam_id', 'range', 'velocity', 'azimuth', 'elevation', 'SNR']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for frame in range(num_frames):
            for _ in range(points_per_frame):
                # 生成随机检测点
                beam_id = random.randint(0, 7)  # 假设8个波束
                range_val = np.random.uniform(1, 30)  # 距离1-30m
                velocity = np.random.uniform(-8, 8)  # 速度-8到8m/s
                azimuth = np.random.uniform(-np.pi/2, np.pi/2)  # 方位角
                elevation = np.random.uniform(-np.pi/4, np.pi/4)  # 俯仰角
                snr = np.random.uniform(8, 25)  # SNR 8-25dB

                writer.writerow({
                    'beam_id': beam_id,
                    'range': f'{range_val:.2f}',
                    'velocity': f'{velocity:.2f}',
                    'azimuth': f'{azimuth:.4f}',
                    'elevation': f'{elevation:.4f}',
                    'SNR': f'{snr:.1f}'
                })

if __name__ == "__main__":
    generate_radar_data(num_frames=20, points_per_frame=100, filename='d:/pyside/mmwave_tracker/data/test_data.csv')
    print("测试数据生成完成：test_data.csv")