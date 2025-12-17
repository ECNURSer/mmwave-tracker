# Main entry point for the mmwave tracker application

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from PySide2.QtWidgets import QApplication
from tracker.tracker import MultiTargetTracker
from gui.main_window import MainWindow

if __name__ == "__main__":
    app = QApplication(sys.argv)
    tracker = MultiTargetTracker()
    window = MainWindow(tracker)
    window.show()
    sys.exit(app.exec_())