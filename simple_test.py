#!/usr/bin/env python3
"""
简单测试跟踪算法
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from tracker.tracker import MultiTargetTracker
from data.data_loader import DataLoader

def simple_test():
    print("测试开始...")
    try:
        # 创建跟踪器
        tracker = MultiTargetTracker()
        print("✓ 跟踪器创建成功")

        # 加载数据
        data_loader = DataLoader('data/test_data.csv')
        print(f"✓ 数据加载成功，共{len(data_loader.data)}个点")

        # 处理一帧数据
        frame_data = data_loader.data[:10]  # 前10个点
        print(f"处理{len(frame_data)}个检测点...")

        targets = tracker.process_frame(frame_data)
        print(f"✓ 处理完成，跟踪到{len(targets)}个目标")

        for i, target in enumerate(targets):
            print(f"  目标{i}: ID={target['target_id']}, 位置=({target['x']:.2f}, {target['y']:.2f}, {target['z']:.2f})")

        print("测试成功！")

    except Exception as e:
        print(f"✗ 测试失败：{e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    simple_test()