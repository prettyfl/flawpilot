import sys
from PyQt5.QtWidgets import *
from PyQt5.QtGui import QIcon, QPixmap
from PyQt5.QtCore import Qt


class TukuProjectWidget(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("New Project")
        self.setGeometry(100, 100, 400, 800)

        main_layout = QVBoxLayout(self)

        title_label = QLabel("New Project")
        main_layout.addWidget(title_label, alignment=Qt.AlignLeft)

        # 图标和标题
        icon_label = QLabel()
        icon_pixmap = QPixmap("path/to/semantic_segmentation_icon.png")
        icon_label.setPixmap(icon_pixmap)
        icon_label.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(icon_label)

        title_label = QLabel("语义分割")
        main_layout.addWidget(title_label, alignment=Qt.AlignCenter)

        # 图像信息部分
        image_info_group = QGroupBox("图像:")
        image_info_layout = QVBoxLayout()
        image_info_group.setLayout(image_info_layout)

        image_count_label = QLabel("图像 72 x 72")
        image_info_layout.addWidget(image_count_label)

        image_name_label = QLabel("名称: 49_42.jpg")
        image_info_layout.addWidget(image_name_label)

        image_path_label = QLabel("路径: D:/wul/...")
        image_info_layout.addWidget(image_path_label)

        image_size_label = QLabel("大小: 512 x 512")
        image_info_layout.addWidget(image_size_label)

        image_tags_label = QLabel("标签区域: 2\nmadian (705 像素)")
        image_info_layout.addWidget(image_tags_label)

        main_layout.addWidget(image_info_group)

        # 拆分映射部分
        split_mapping_group = QGroupBox("拆分映射:")
        split_mapping_layout = QVBoxLayout()
        split_mapping_group.setLayout(split_mapping_layout)

        split_combobox = QComboBox()
        split_combobox.addItem("Split-240403-232156")
        split_mapping_layout.addWidget(split_combobox)

        split_info_label = QLabel("该拆分由训练使用，无法更改。")
        split_mapping_layout.addWidget(split_info_label)

        split_checkbox = QCheckBox("不在任何一个拆分集里")
        split_mapping_layout.addWidget(split_checkbox)

        split_buttons_layout = QHBoxLayout()
        train_button = QPushButton("训练")
        split_buttons_layout.addWidget(train_button)

        validate_button = QPushButton("验证")
        split_buttons_layout.addWidget(validate_button)

        test_button = QPushButton("测试")
        split_buttons_layout.addWidget(test_button)

        split_mapping_layout.addLayout(split_buttons_layout)

        main_layout.addWidget(split_mapping_group)

        # 底部滑动条
        slider = QSlider(Qt.Horizontal)
        main_layout.addWidget(slider)
        main_layout.addStretch()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = TukuProjectWidget()
    window.show()
    sys.exit(app.exec_())
