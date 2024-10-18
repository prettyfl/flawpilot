import sys
from PyQt5.QtWidgets import QApplication, QWidget, QHBoxLayout, QSplitter, QSlider
from PyQt5.QtCore import Qt, QTimer
from .TukuProjectWidget import TukuProjectWidget
from .TukuViewWidget import TukuViewWidget

class TukuWidget(QWidget):
    def __init__(self, image_dir):
        super().__init__()

        self.setWindowTitle("Tuku Widget")
        self.setGeometry(100, 100, 800, 600)

        self.project_widget = TukuProjectWidget()
        self.view_widget = TukuViewWidget(image_dir)

        self.project_widget.setMaximumWidth(400)
        self.project_widget.setMinimumWidth(200)

        main_layout = QHBoxLayout(self)
        self.splitter = QSplitter(Qt.Horizontal)
        self.splitter.addWidget(self.project_widget)
        self.splitter.addWidget(self.view_widget)
        self.splitter.setSizes([300, 900])
        main_layout.addWidget(self.splitter)

        self.resize_timer = QTimer(self)
        self.resize_timer.setSingleShot(True)
        self.resize_timer.timeout.connect(self.update_layout)

    def update_image_size(self):
        new_size = self.image_size_slider.value()
        self.view_widget.update_image_size(new_size)

    def resizeEvent(self, event):
        max_right_width = self.width() - self.project_widget.minimumWidth()
        self.view_widget.setMaximumWidth(max_right_width)
        self.resize_timer.start(100)
        super().resizeEvent(event)

    def update_layout(self):
        self.splitter.update()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    image_dir = "D:/WorkCode/CVIS/data/VOCdevkitCrop256/VOC2007/JPEGImages"
    window = TukuWidget(image_dir)
    window.show()

    sys.exit(app.exec_())