import os
import sys

import numpy as np
import pyqtgraph as pg

from PySide6.QtCore import QThread, Signal, Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
    QHeaderView,
)

try:
    import pyqtgraph.opengl as gl
except Exception:  # pragma: no cover
    gl = None

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from data.data_loader import DataLoader
from data.simulator import DroneSimulator


class TrackingThread(QThread):
    update_signal = Signal(list, dict)

    def __init__(self, tracker):
        super().__init__()
        self.tracker = tracker
        self.data_loader = None
        self.simulator = DroneSimulator()
        self.use_simulation = True
        self.running = False
        self.interval_ms = 100

    def run(self):
        self.running = True
        while self.running:
            if self.use_simulation or not self.data_loader:
                detections = self.simulator.next_frame()
            else:
                detections = self.data_loader.next_frame()

            result = self.tracker.process_frame(detections)
            self.update_signal.emit(detections, result)
            self.msleep(self.interval_ms)

    def stop(self):
        self.running = False

    def set_simulation_mode(self, use_simulation=True):
        self.use_simulation = use_simulation
        if self.data_loader:
            self.data_loader.reset()


class MainWindow(QMainWindow):
    def __init__(self, tracker):
        super().__init__()
        self.tracker = tracker
        self.data_loader = None
        self.tracking_active = False
        self.track_items = {}
        self.color_map = {}
        self.max_history_points = 20

        self.setWindowTitle("mmWave 3D Radar Tracking Console")
        self.setGeometry(80, 80, 1500, 900)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QHBoxLayout(central_widget)

        display_group = QGroupBox("3D Tactical View")
        display_layout = QVBoxLayout(display_group)

        pg.setConfigOption("background", (8, 12, 18))
        pg.setConfigOption("foreground", (230, 230, 230))

        if gl:
            self.gl_view = gl.GLViewWidget()
            self.gl_view.setCameraPosition(distance=120, elevation=18, azimuth=45)
            self.gl_view.setBackgroundColor((10, 14, 20))

            grid = gl.GLGridItem()
            grid.setSize(200, 200)
            grid.setSpacing(10, 10)
            grid.translate(0, 0, 0)
            self.gl_view.addItem(grid)

            self._add_axes()

            self.det_scatter = gl.GLScatterPlotItem(size=3, color=(0.6, 0.6, 0.7, 0.45))
            self.track_scatter = gl.GLScatterPlotItem(size=10, color=(0.2, 0.9, 0.9, 1.0))
            self.tentative_scatter = gl.GLScatterPlotItem(size=8, color=(1.0, 0.7, 0.2, 0.9))
            self.gl_view.addItem(self.det_scatter)
            self.gl_view.addItem(self.track_scatter)
            self.gl_view.addItem(self.tentative_scatter)

            display_layout.addWidget(self.gl_view)
        else:
            self.plot = pg.PlotWidget()
            self.plot.setAspectLocked(True)
            self.plot.setTitle("Radar Point Cloud (2D fallback)")
            self.plot.setLabel("left", "Y (m)")
            self.plot.setLabel("bottom", "X (m)")
            self.plot.setXRange(-80, 80)
            self.plot.setYRange(-80, 80)
            self.plot.showGrid(x=True, y=True, alpha=0.3)
            self.scatter = pg.ScatterPlotItem(size=5, pen=pg.mkPen(None), brush=pg.mkBrush(180, 180, 200, 120))
            self.plot.addItem(self.scatter)
            display_layout.addWidget(self.plot)

        layout.addWidget(display_group, 3)

        control_group = QGroupBox("Control & Status")
        control_layout = QVBoxLayout(control_group)

        self.start_btn = QPushButton("Start")
        self.start_btn.clicked.connect(self.start_tracking)
        control_layout.addWidget(self.start_btn)

        self.stop_btn = QPushButton("Stop")
        self.stop_btn.clicked.connect(self.stop_tracking)
        self.stop_btn.setEnabled(False)
        control_layout.addWidget(self.stop_btn)

        source_group = QGroupBox("Data Source")
        source_layout = QVBoxLayout(source_group)

        self.use_sim_checkbox = QCheckBox("Use simulation")
        self.use_sim_checkbox.setChecked(True)
        self.use_sim_checkbox.stateChanged.connect(self.on_source_toggle)
        source_layout.addWidget(self.use_sim_checkbox)

        self.load_btn = QPushButton("Load CSV")
        self.load_btn.clicked.connect(self.load_data)
        source_layout.addWidget(self.load_btn)

        control_layout.addWidget(source_group)

        display_toggle_group = QGroupBox("Display Options")
        display_toggle_layout = QVBoxLayout(display_toggle_group)
        self.show_detections = QCheckBox("Show detections")
        self.show_detections.setChecked(True)
        self.show_tracks = QCheckBox("Show tracks")
        self.show_tracks.setChecked(True)
        self.show_tentative = QCheckBox("Show tentative")
        self.show_tentative.setChecked(True)
        self.show_history = QCheckBox("Show history")
        self.show_history.setChecked(True)
        display_toggle_layout.addWidget(self.show_detections)
        display_toggle_layout.addWidget(self.show_tracks)
        display_toggle_layout.addWidget(self.show_tentative)
        display_toggle_layout.addWidget(self.show_history)
        control_layout.addWidget(display_toggle_group)

        param_group = QGroupBox("Parameters")
        param_layout = QVBoxLayout(param_group)

        self.snr_slider = self._make_slider("SNR min", 0, 40, 10, param_layout)
        self.range_slider = self._make_slider("Range max", 10, 150, 80, param_layout)
        self.history_slider = self._make_slider("Trail length", 5, 60, 20, param_layout)
        self.speed_slider = self._make_slider("Playback (ms)", 30, 300, 100, param_layout)

        control_layout.addWidget(param_group)

        self.info_label = QLabel("Ready")
        control_layout.addWidget(self.info_label)

        self.track_table = QTableWidget(0, 10)
        self.track_table.setHorizontalHeaderLabels(
            ["ID", "State", "X", "Y", "Z", "Vx", "Vy", "Vz", "Age", "Hits"]
        )
        header = self.track_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)
        control_layout.addWidget(self.track_table, 1)

        layout.addWidget(control_group, 2)

        self.tracking_thread = TrackingThread(self.tracker)
        self.tracking_thread.update_signal.connect(self.update_display)

    def _add_axes(self):
        axis_len = 60
        x_axis = gl.GLLinePlotItem(pos=np.array([[0, 0, 0], [axis_len, 0, 0]]), color=(1, 0.2, 0.2, 0.9), width=2)
        y_axis = gl.GLLinePlotItem(pos=np.array([[0, 0, 0], [0, axis_len, 0]]), color=(0.2, 1, 0.2, 0.9), width=2)
        z_axis = gl.GLLinePlotItem(pos=np.array([[0, 0, 0], [0, 0, axis_len]]), color=(0.2, 0.6, 1, 0.9), width=2)
        self.gl_view.addItem(x_axis)
        self.gl_view.addItem(y_axis)
        self.gl_view.addItem(z_axis)

    def _make_slider(self, label, min_val, max_val, default, parent_layout):
        group = QHBoxLayout()
        group.addWidget(QLabel(f"{label}:"))
        slider = QSlider(Qt.Horizontal)
        slider.setRange(min_val, max_val)
        slider.setValue(default)
        slider.valueChanged.connect(self.update_preprocessor_params)
        value_label = QLabel(str(default))
        slider.valueChanged.connect(lambda v: value_label.setText(str(v)))
        group.addWidget(slider)
        group.addWidget(value_label)
        parent_layout.addLayout(group)
        return slider

    def _color_for_id(self, track_id):
        if track_id not in self.color_map:
            palette = [
                (31, 119, 180),
                (255, 127, 14),
                (44, 160, 44),
                (214, 39, 40),
                (148, 103, 189),
                (140, 86, 75),
                (227, 119, 194),
                (127, 127, 127),
                (188, 189, 34),
                (23, 190, 207),
            ]
            self.color_map[track_id] = palette[track_id % len(palette)]
        return self.color_map[track_id]

    def on_source_toggle(self):
        use_sim = self.use_sim_checkbox.isChecked()
        self.tracking_thread.set_simulation_mode(use_sim)

    def start_tracking(self):
        if not self.tracking_active:
            if not self.tracking_thread.isRunning():
                self.tracking_thread.start()
            self.tracking_active = True
            self.start_btn.setEnabled(False)
            self.stop_btn.setEnabled(True)

    def stop_tracking(self):
        if self.tracking_active:
            self.tracking_thread.stop()
            self.tracking_thread.wait(1000)
            self.tracking_active = False
            self.start_btn.setEnabled(True)
            self.stop_btn.setEnabled(False)

    def load_data(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Select CSV data", "", "CSV files (*.csv)")
        if file_path:
            self.data_loader = DataLoader(file_path)
            self.tracking_thread.data_loader = self.data_loader
            self.use_sim_checkbox.setChecked(False)
            self.info_label.setText(f"Loaded {os.path.basename(file_path)}")

    def update_preprocessor_params(self):
        self.tracker.preprocessor.snr_threshold = float(self.snr_slider.value())
        self.tracker.preprocessor.range_max = float(self.range_slider.value())
        self.max_history_points = int(self.history_slider.value())
        self.tracking_thread.interval_ms = int(self.speed_slider.value())

    def update_display(self, detections, result):
        detections_cart = result.get("detections_cartesian", [])
        confirmed = result.get("confirmed", [])
        tentative = result.get("tentative", [])
        tracks = confirmed + tentative

        self.info_label.setText(
            f"Detections: {len(detections)} | Tracks: {len(confirmed)} (confirmed), {len(tentative)} (tentative)"
        )

        if gl:
            if self.show_detections.isChecked():
                det_points = np.array([[d["x"], d["y"], d["z"]] for d in detections_cart], dtype=float)
                if det_points.size == 0:
                    det_points = np.empty((0, 3))
                self.det_scatter.setData(pos=det_points)
            else:
                self.det_scatter.setData(pos=np.empty((0, 3)))

            if self.show_tracks.isChecked():
                conf_points = np.array([[t["x"], t["y"], t["z"]] for t in confirmed], dtype=float)
                if conf_points.size == 0:
                    conf_points = np.empty((0, 3))
                self.track_scatter.setData(pos=conf_points)
            else:
                self.track_scatter.setData(pos=np.empty((0, 3)))

            if self.show_tentative.isChecked():
                tent_points = np.array([[t["x"], t["y"], t["z"]] for t in tentative], dtype=float)
                if tent_points.size == 0:
                    tent_points = np.empty((0, 3))
                self.tentative_scatter.setData(pos=tent_points)
            else:
                self.tentative_scatter.setData(pos=np.empty((0, 3)))

            active_ids = set()
            for track in tracks:
                track_id = track["target_id"]
                active_ids.add(track_id)

                if not self.show_history.isChecked():
                    continue

                history = np.array(track.get("history", []), dtype=float)
                if history.size == 0:
                    continue
                history = history[-self.max_history_points :]

                if track_id not in self.track_items:
                    color = self._color_for_id(track_id)
                    line = gl.GLLinePlotItem(color=(*[c / 255.0 for c in color], 0.8), width=2)
                    self.track_items[track_id] = line
                    self.gl_view.addItem(line)

                self.track_items[track_id].setData(pos=history)

            for track_id in list(self.track_items.keys()):
                if track_id not in active_ids or not self.show_history.isChecked():
                    self.gl_view.removeItem(self.track_items[track_id])
                    del self.track_items[track_id]
        else:
            det_points = [(d["x"], d["y"]) for d in detections_cart]
            if det_points:
                self.scatter.setData([p[0] for p in det_points], [p[1] for p in det_points])
            else:
                self.scatter.setData([], [])

        self._update_track_table(tracks)

    def _update_track_table(self, tracks):
        self.track_table.setRowCount(len(tracks))
        for row, track in enumerate(tracks):
            values = [
                track["target_id"],
                track["state"],
                f"{track['x']:.2f}",
                f"{track['y']:.2f}",
                f"{track['z']:.2f}",
                f"{track['vx']:.2f}",
                f"{track['vy']:.2f}",
                f"{track['vz']:.2f}",
                track["age"],
                track["hits"],
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                if col == 1:
                    if track["state"] == "CONFIRMED":
                        item.setForeground(pg.mkColor(80, 200, 120))
                    else:
                        item.setForeground(pg.mkColor(240, 200, 80))
                self.track_table.setItem(row, col, item)

    def closeEvent(self, event):
        self.stop_tracking()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    from tracker.tracker import MultiTargetTracker

    tracker = MultiTargetTracker()
    window = MainWindow(tracker)
    window.show()
    sys.exit(app.exec())