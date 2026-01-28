# mmWave 跟踪器（FMCW，3D 多目标）

本项目为 FMCW 雷达检测点实现了一个 3D 多目标跟踪流水线，并包含一个用于可视化的 PySide6 GUI。当没有真实数据时，它包含一个专注于无人机场景的模拟器来生成合成检测数据。

## 功能
- 基于极坐标雷达测量的 3D 恒定速度扩展卡尔曼滤波器
- 使用马氏距离门控的全局最近邻数据关联算法
- 预处理滤波器（信噪比、距离、速度）
- PySide6 + pyqtgraph 可视化（支持 OpenGL 的 3D 视图，2D 视图作为后备方案）
- 用于模拟无人机目标的仿真数据生成器

## 项目结构
- `main.py` - 应用程序入口点
- `gui/main_window.py` - PySide6 GUI 和可视化
- `tracker/`
  - `tracker.py` - 多目标跟踪流水线
  - `filters/ekf.py` - EKF 测量和更新
  - `association/gnn.py` - GNN 数据关联
  - `track/track.py` - 航迹状态管理
  - `utils/preprocessor.py` - 检测点过滤器
  - `utils/geometry.py` - 坐标变换
- `data/`
  - `data_loader.py` - CSV 加载器和帧迭代器
  - `simulator.py` - 无人机仿真数据生成器
- `generate_test_data.py` - 生成示例 CSV 数据

## 数据格式
检测点矩阵为 6 维：
```
[波束ID, 距离, 速度, 方位角, 俯仰角, 信噪比]
```
推荐的 CSV 列格式：
```
帧编号, 波束ID, 距离, 速度, 方位角, 俯仰角, 信噪比
```
- `距离` 单位为米
- `速度` 为径向速度（米/秒）
- `方位角` 和 `俯仰角` 单位为弧度
- `信噪比` 单位为分贝

如果 CSV 中缺少 `帧编号` 列，加载器将使用 `frame_size`（默认 100）对数据进行分块。

## 快速开始
1) 安装依赖
```
pip install -r requirements.txt
```

2) 生成示例数据
```
python generate_test_data.py
```

3) 运行 GUI
```
python main.py
```

## 模拟
`data/simulator.py` 在 3D 空间中模拟多个目标的无人机运动，并添加噪声和杂波。它输出的 6 维检测格式与跟踪器使用的格式相同。可以调整 `DroneSimulator` 中的参数来改变目标数量、噪声和范围。

## 说明
- 3D 可视化使用了 `pyqtgraph.opengl` 和 `PyOpenGL`。如果 OpenGL 不可用，GUI 将回退到 2D XY 平面图。
- 角度在内部进行了归一化处理，以防止环绕问题。

## 待办事项列表
- [ ] 在 3D 视图中添加航迹 ID 标签
- [ ] 从 GUI 添加可配置的测量/过程噪声
- [ ] 添加已跟踪轨迹的 CSV 导出功能
- [ ] 为 EKF 和关联门控添加单元测试
- [ ] 添加检测点聚类 / CFAR 预处理
- [ ] 添加雷达坐标校准参数
- [ ] 添加多雷达融合接口
- [ ] 改进模拟器中的杂波建模和遮挡处理
- [ ] 添加场景预设（悬停、巡逻、集群）
- [ ] 添加日志记录和性能指标