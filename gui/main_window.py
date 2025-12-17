import sys
from PySide2.QtWidgets import QApplication, QMainWindow, QVBoxLayout, QHBoxLayout, QWidget, QPushButton, QSlider, QLabel, QGroupBox, QFileDialog
from PySide2.QtCore import QTimer, QThread, Signal, Qt
import pyqtgraph as pg
import numpy as np
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from data.data_loader import DataLoader

class TrackingThread(QThread):
    update_signal = Signal(list, list)  # 信号：点云数据, 目标列表

    def __init__(self, tracker, data_loader=None):
        super().__init__()
        self.tracker = tracker
        self.data_loader = data_loader
        self.running = False  # 初始化为False
        self.frame_idx = 0
        self.use_simulation = True  # 是否使用模拟数据

    def run(self):
        self.running = True
        while self.running:
            if self.data_loader and not self.use_simulation:
                # 从数据加载器获取帧
                frames = self.data_loader.get_all_frames()
                if self.frame_idx < len(frames):
                    detections = frames[self.frame_idx]
                    self.frame_idx += 1
                else:
                    self.frame_idx = 0  # 循环播放
                    detections = frames[0]
            else:
                # 模拟数据
                detections = self.generate_sample_detections()

            targets = self.tracker.process_frame(detections)
            self.update_signal.emit(detections, targets)
            self.msleep(100)  # 模拟帧率

    def stop(self):
        self.running = False

    def set_simulation_mode(self, use_simulation=True):
        self.use_simulation = use_simulation
        if use_simulation:
            self.frame_idx = 0  # 重置帧索引

    def generate_sample_detections(self):
        # 生成示例检测点
        num_points = np.random.randint(10, 50)
        detections = []
        for _ in range(num_points):
            r = np.random.uniform(1, 20)
            az = np.random.uniform(-np.pi/2, np.pi/2)
            el = np.random.uniform(-np.pi/4, np.pi/4)
            v = np.random.uniform(-5, 5)
            snr = np.random.uniform(10, 30)
            x = r * np.cos(el) * np.cos(az)
            y = r * np.cos(el) * np.sin(az)
            z = r * np.sin(el)
            detections.append({'range': r, 'azimuth': az, 'elevation': el, 'velocity': v, 'snr': snr, 'x': x, 'y': y, 'z': z})
        return detections

class MainWindow(QMainWindow):
    def __init__(self, tracker):
        super().__init__()
        self.tracker = tracker
        self.data_loader = None
        self.is_playing = False
        self.tracking_active = False

        self.setWindowTitle("毫米波雷达多目标跟踪")
        self.setGeometry(100, 100, 1200, 800)

        # 创建中央部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QHBoxLayout(central_widget)

        # 左侧：显示区域
        display_group = QGroupBox("显示")
        display_layout = QVBoxLayout(display_group)

        # pyqtgraph 3D显示
        self.view = pg.GraphicsLayoutWidget()
        self.plot = self.view.addPlot()
        self.plot.setAspectLocked(True)
        self.plot.setTitle("雷达点云与目标轨迹")
        self.plot.setLabel('left', 'Y (m)')
        self.plot.setLabel('bottom', 'X (m)')

        # 设置固定范围，避免跳动
        self.plot.setXRange(-30, 30)
        self.plot.setYRange(-30, 30)

        self.scatter = pg.ScatterPlotItem(size=5, pen=pg.mkPen(None), brush=pg.mkBrush(255, 255, 255, 120))
        self.plot.addItem(self.scatter)

        # 轨迹显示
        self.trajectory_scatter = pg.ScatterPlotItem(size=8, pen=pg.mkPen('r'), brush=pg.mkBrush('r'))
        self.plot.addItem(self.trajectory_scatter)

        display_layout.addWidget(self.view)
        layout.addWidget(display_group, 3)

        # 右侧：控制面板
        control_group = QGroupBox("控制")
        control_layout = QVBoxLayout(control_group)

        # 启动/停止按钮
        self.start_btn = QPushButton("启动跟踪")
        self.start_btn.clicked.connect(self.start_tracking)
        control_layout.addWidget(self.start_btn)

        self.stop_btn = QPushButton("停止跟踪")
        self.stop_btn.clicked.connect(self.stop_tracking)
        self.stop_btn.setEnabled(False)
        control_layout.addWidget(self.stop_btn)

        # 参数调整
        param_group = QGroupBox("参数调整")
        param_layout = QVBoxLayout(param_group)

        # SNR门限
        snr_layout = QHBoxLayout()
        snr_layout.addWidget(QLabel("SNR门限:"))
        self.snr_slider = QSlider()
        self.snr_slider.setOrientation(Qt.Vertical)  # 垂直
        self.snr_slider.setRange(0, 50)
        self.snr_slider.setValue(10)
        self.snr_slider.valueChanged.connect(self.update_preprocessor_params)
        snr_layout.addWidget(self.snr_slider)
        self.snr_label = QLabel("10")
        snr_layout.addWidget(self.snr_label)
        param_layout.addLayout(snr_layout)

        # 距离范围
        range_layout = QHBoxLayout()
        range_layout.addWidget(QLabel("距离范围:"))
        self.range_slider = QSlider()
        self.range_slider.setOrientation(Qt.Vertical)
        self.range_slider.setRange(1, 50)
        self.range_slider.setValue(20)
        self.range_slider.valueChanged.connect(self.update_preprocessor_params)
        range_layout.addWidget(self.range_slider)
        self.range_label = QLabel("20")
        range_layout.addWidget(self.range_label)
        param_layout.addLayout(range_layout)

        control_layout.addWidget(param_group)

        # 数据回放
        replay_group = QGroupBox("数据回放")
        replay_layout = QVBoxLayout(replay_group)

        self.load_btn = QPushButton("加载数据")
        self.load_btn.clicked.connect(self.load_data)
        replay_layout.addWidget(self.load_btn)

        self.play_pause_btn = QPushButton("播放")
        self.play_pause_btn.clicked.connect(self.toggle_play_pause)
        self.play_pause_btn.setEnabled(False)
        replay_layout.addWidget(self.play_pause_btn)

        control_layout.addWidget(replay_group)

        layout.addWidget(control_group, 1)

        # 连接滑块信号
        self.snr_slider.valueChanged.connect(lambda v: self.snr_label.setText(str(v)))
        self.range_slider.valueChanged.connect(lambda v: self.range_label.setText(str(v)))

        # 跟踪线程
        self.tracking_thread = TrackingThread(self.tracker, self.data_loader)
        self.tracking_thread.update_signal.connect(self.update_display)

    def start_tracking(self):
        if not self.tracking_active:
            self.tracking_thread.set_simulation_mode(True)  # 使用模拟数据
            if not self.tracking_thread.isRunning():
                self.tracking_thread.start()
            self.tracking_active = True
            self.start_btn.setEnabled(False)
            self.stop_btn.setEnabled(True)

    def stop_tracking(self):
        if self.tracking_active:
            self.tracking_thread.stop()
            self.tracking_thread.wait(1000)  # 等待1秒
            self.tracking_active = False
            self.start_btn.setEnabled(True)
            self.stop_btn.setEnabled(False)

    def load_data(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "选择数据文件", "", "CSV files (*.csv)")
        if file_path:
            self.data_loader = DataLoader(file_path)
            self.play_pause_btn.setEnabled(True)
            self.play_pause_btn.setText("播放")
            self.tracking_thread.data_loader = self.data_loader
            print(f"已加载数据文件：{file_path}")

    def toggle_play_pause(self):
        if self.is_playing:
            # 暂停数据回放
            self.is_playing = False
            self.play_pause_btn.setText("播放")
            if self.tracking_active:
                self.stop_tracking()
        else:
            # 开始数据回放
            self.is_playing = True
            self.play_pause_btn.setText("暂停")
            # 停止当前的跟踪线程
            if self.tracking_active:
                self.stop_tracking()
            # 启动数据回放模式
            self.tracking_thread.set_simulation_mode(False)  # 使用数据文件
            if not self.tracking_thread.isRunning():
                self.tracking_thread.start()
            self.tracking_active = True

    def update_preprocessor_params(self):
        snr = self.snr_slider.value()
        range_max = self.range_slider.value()
        self.tracker.preprocessor.snr_threshold = snr
        self.tracker.preprocessor.range_max = range_max

    def update_display(self, detections, targets):
        # 更新点云 - 需要将极坐标转换为笛卡尔坐标
        if detections:
            # 将极坐标转换为笛卡尔坐标用于显示
            cartesian_detections = []
            for det in detections:
                if 'x' in det and 'y' in det:
                    # 已经是笛卡尔坐标
                    cartesian_detections.append(det)
                else:
                    # 转换为笛卡尔坐标
                    r = det['range']
                    az = det['azimuth']
                    el = det['elevation']
                    x = r * np.cos(el) * np.cos(az)
                    y = r * np.cos(el) * np.sin(az)
                    cartesian_detections.append({'x': x, 'y': y})

            x = [d['x'] for d in cartesian_detections]
            y = [d['y'] for d in cartesian_detections]
            self.scatter.setData(x=x, y=y)

        # 更新目标轨迹
        if targets:
            tx = [t['x'] for t in targets]
            ty = [t['y'] for t in targets]
            self.trajectory_scatter.setData(x=tx, y=ty)

    def closeEvent(self, event):
        self.stop_tracking()
        event.accept()