# mmWave 3D Multi-Target Tracking (FMCW)

本项目实现了基于 FMCW 雷达检测点的 3D 多目标跟踪原型算法，并提供 PySide6 + pyqtgraph 的 GUI 显控界面。支持仿真数据生成与 CSV 数据回放。

## 功能概述
- 3D 恒定速度模型 EKF（量测为极坐标：距离/方位/俯仰/径向速度）
- GNN（匈牙利算法）数据关联 + 马氏门限
- 预处理过滤（SNR、距离、速度）
- 3D 显控界面：点云、轨迹、已确认/暂定目标显示 + 参数调节
- 仿真无人机多目标场景（默认 5 个目标）

## 项目结构
- `main.py` 应用入口
- `gui/main_window.py` GUI 显控界面
- `tracker/`
  - `tracker.py` 跟踪主流程
  - `filters/ekf.py` 扩展卡尔曼滤波器
  - `association/gnn.py` 数据关联
  - `track/track.py` 轨迹状态管理
  - `utils/preprocessor.py` 预处理过滤
  - `utils/geometry.py` 坐标/量测转换
- `data/`
  - `data_loader.py` CSV 加载与帧迭代
  - `simulator.py` 无人机仿真数据生成
  - `test_data.csv` 示例数据
- `generate_test_data.py` 生成仿真 CSV 数据
- `simple_test.py` / `test_tracker.py` 快速测试脚本

## 数据格式
单个检测点 6 维：
```
[beam_id, range, velocity, azimuth, elevation, snr]
```
推荐 CSV 列：
```
frame, beam_id, range, velocity, azimuth, elevation, snr
```
- `range`：米
- `velocity`：径向速度 m/s
- `azimuth` / `elevation`：弧度
- `snr`：dB

如果 CSV 不包含 `frame` 列，`data_loader.py` 将按 `frame_size` 分块。

## 快速开始
1) 安装依赖
```
pip install -r requirements.txt
```

2) 生成仿真数据（默认 5 目标）
```
python generate_test_data.py
```

3) 运行 GUI
```
python main.py
```

## 算法实现说明
- **运动模型**：3D 恒定速度模型（状态 6 维：x, y, z, vx, vy, vz）
- **量测模型**：极坐标量测（range, azimuth, elevation, radial velocity）
- **滤波**：EKF 预测 + 更新
- **数据关联**：基于马氏距离的 GNN 全局最优分配
- **轨迹管理**：
  - 轨迹初始化：未关联检测新建轨迹
  - 轨迹确认：命中次数达到阈值确认
  - 轨迹删除：连续丢失达到阈值删除

## 仿真说明
`data/simulator.py` 提供无人机多目标运动模型：
- 平滑转向 + 速度/加速度约束
- 边界回避与高度限制
- 量测噪声 + 杂波点

可通过 `DroneSimulator` 参数调节目标数、噪声、杂波等。

## GUI 功能
- 3D 点云与轨迹显示
- 显示开关：检测点/轨迹/暂定轨迹
- 轨迹长度、播放速度、SNR/距离阈值调节
- 目标列表表格（ID、位置、速度、状态等）

## TODO（按优先级）
### P0（优先解决）
- [ ] 目标进入距离阈值变色告警（可调阈值）
- [ ] 目标轨迹稳定性优化（确认/删除阈值、门限与噪声调参）

### P1（增强体验与可用性）
- [ ] 轨迹导出 CSV（位置/速度随时间）
- [ ] 可配置 EKF/关联参数（过程噪声、量测噪声、门限）
- [ ] 目标锁定/高亮 + 列表联动
- [ ] 目标状态面板（告警列表、统计）

### P2（扩展功能）
- [ ] 轨迹真值对比/误差评估
- [ ] 更丰富仿真场景（悬停/巡航/编队）

## 依赖
- PySide6
- pyqtgraph
- PyOpenGL
- numpy
- scipy