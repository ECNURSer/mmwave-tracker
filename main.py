import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from PySide6.QtWidgets import QApplication

from tracker.tracker import MultiTargetTracker
from gui.main_window import MainWindow


def main():
    app = QApplication(sys.argv)
    tracker = MultiTargetTracker()
    window = MainWindow(tracker)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()