#!/usr/bin/env python3
"""
测试毫米波雷达多目标跟踪算法
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from tracker.tracker import MultiTargetTracker
from data.data_loader import DataLoader
import numpy as np

def test_tracker():
    """测试跟踪算法"""
    try:
        print("初始化多目标跟踪器...")
        tracker = MultiTargetTracker()

        print("加载测试数据...")
        data_loader = DataLoader(r'mmwave_tracker\data\test_data.csv')

        print(f"数据总点数：{len(data_loader.data)}")

        # 模拟处理多帧数据，每帧随机选择一些点
        frame_count = 0
        total_targets = 0

        for frame_idx in range(5):  # 处理5帧
            # 随机选择20-50个检测点作为一帧
            num_points = np.random.randint(20, 51)
            indices = np.random.choice(len(data_loader.data), num_points, replace=False)
            frame_data = [data_loader.data[i] for i in indices]

            print(f"处理第{frame_idx + 1}帧，检测点数量：{len(frame_data)}")

            # 处理帧
            targets = tracker.process_frame(frame_data)
            frame_count += 1
            total_targets += len(targets)

            print(f"  跟踪到目标数量：{len(targets)}")
            for target in targets[:2]:  # 只显示前2个目标
                print(f"    ID: {target['target_id']}, 位置: ({target['x']:.2f}, {target['y']:.2f}, {target['z']:.2f}), 置信度: {target['confidence']:.2f}")
        print("测试完成！")
        print(f"总帧数：{frame_count}")
        print(f"平均每帧目标数：{total_targets / frame_count:.1f}")

    except Exception as e:
        print(f"测试出错：{e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_tracker()