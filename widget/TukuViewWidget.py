import sys
import os
from PyQt5.QtWidgets import *
from PyQt5.QtGui import QPixmap, QIcon
from PyQt5.QtCore import Qt, QSize
from PyQt5.QtGui import QPixmap, QPainter, QColor

class TukuViewWidget(QWidget):
    def __init__(self, image_dir):
        super().__init__()

        self.setWindowTitle("Tuku View")
        self.setGeometry(100, 100, 800, 600)

        self.image_dir = image_dir
        self.image_frames = []

        main_layout = QVBoxLayout(self)

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        main_layout.addWidget(self.scroll_area)

        self.scroll_content = QWidget()
        self.scroll_area.setWidget(self.scroll_content)

        self.grid_layout = QGridLayout(self.scroll_content)

        self.load_images()

    def has_files(self, directory):

        if not os.path.exists(directory):
            return False

        for filename in os.listdir(directory):
            if os.path.isfile(os.path.join(directory, filename)):
                return True
        return False

    def load_images(self):
        has_file = self.has_files(self.image_dir)
        if has_file:
            for image_name in os.listdir(self.image_dir):
                if image_name.endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
                    image_path = os.path.join(self.image_dir, image_name)
                    image_frame = self.create_image_frame(image_path, image_name)
                    self.image_frames.append(image_frame)
            self.update_grid_layout()
        else:
            print("No image files in the directory.")

    def create_label_icon(self,color,width, height):
        pixmap = QPixmap(width, height)
        painter = QPainter(pixmap)
        painter.setPen(Qt.NoPen)
        painter.setBrush(color)
        painter.drawRect(pixmap.rect())
        painter.end()
        return pixmap

    def create_image_frame(self, image_path, image_name):
        frame = QFrame()
        frame_layout = QVBoxLayout(frame)

        # 图像标签
        image_label = QLabel()
        pixmap = QPixmap(image_path)
        image_label.setPixmap(pixmap.scaled(150, 150, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        frame_layout.addWidget(image_label)

        # 图像名称标签
        name_label = QLabel(image_name)
        frame_layout.addWidget(name_label, alignment=Qt.AlignCenter)

        # 标注状态图标
        status_icon = QLabel()
        color = QColor(255, 0, 0)
        label_icon = self.create_label_icon(color,16,16)
        status_icon.setPixmap(label_icon)
        frame_layout.addWidget(status_icon, alignment=Qt.AlignRight)

        return frame

    def update_grid_layout(self):
        for i in reversed(range(self.grid_layout.count())):
            self.grid_layout.itemAt(i).widget().setParent(None)

        col_count = max(1, self.width() // 200)
        row = 0
        col = 0
        for frame in self.image_frames:
            self.grid_layout.addWidget(frame, row, col)
            col += 1
            if col >= col_count:
                col = 0
                row += 1

    def resizeEvent(self, event):
        self.update_grid_layout()
        super().resizeEvent(event)

if __name__ == "__main__":
    app = QApplication(sys.argv)

    image_dir = "D:/WorkCode/CVIS/data/VOCdevkitCrop256/VOC2007/JPEGImages"
    window = TukuViewWidget(image_dir)
    window.show()

    sys.exit(app.exec_())