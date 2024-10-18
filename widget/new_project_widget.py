import sys
from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout, QGridLayout, QLabel, QPushButton, QLineEdit, QTextEdit, QFileDialog, QCheckBox, QHBoxLayout
from PyQt5.QtGui import QIcon
from PyQt5.QtCore import Qt

class NewProjectWidget(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("创建新项目")
        self.setGeometry(100, 100, 1000, 600)
        # self.setStyleSheet("background-color: #2b2b2b; color: white;")

        # 主布局
        main_layout = QVBoxLayout(self)

        # 顶部标题
        title_label = QLabel("创建新项目")
        # title_label.setStyleSheet("font-size: 24px; font-weight: bold;")
        main_layout.addWidget(title_label, alignment=Qt.AlignLeft)

        # 中间部分布局
        middle_layout = QGridLayout()
        main_layout.addLayout(middle_layout)

        # 导入数据集按钮
        import_button = QPushButton("导入数据集")
        # import_button.setIcon(QIcon("path/to/import_icon.png"))
        # import_button.setStyleSheet("background-color: #444; padding: 10px;")
        middle_layout.addWidget(import_button, 0, 0, 1, 2)

        # 深度学习方法按钮
        methods = [
            ("分类", "path/to/classification_icon.png"),
            ("异常检测", "path/to/anomaly_detection_icon.png"),
            ("对象检测\n轴对齐矩形", "path/to/object_detection_aligned_icon.png"),
            ("对象检测\n自由矩形", "path/to/object_detection_free_icon.png"),
            ("语义分割", "path/to/semantic_segmentation_icon.png"),
            ("实例分割\n轴对齐边界框", "path/to/instance_segmentation_icon.png"),
            ("Deep OCR", "path/to/deep_ocr_icon.png")
        ]

        for i, (text, icon_path) in enumerate(methods):
            button = QPushButton(text)
            button.setIcon(QIcon(icon_path))
            # button.setStyleSheet("background-color: #444; padding: 10px;")
            middle_layout.addWidget(button, 1 + i // 2, i % 2)

        # 项目名称输入框
        project_name_label = QLabel("项目名称")
        project_name_label.setStyleSheet("font-size: 16px;")
        main_layout.addWidget(project_name_label, alignment=Qt.AlignLeft)
        self.project_name_input = QLineEdit()
        # self.project_name_input.setStyleSheet("background-color: #333; padding: 10px;")
        main_layout.addWidget(self.project_name_input)

        # 项目描述输入框
        project_desc_label = QLabel("输入对项目的说明")
        project_desc_label.setStyleSheet("font-size: 16px;")
        main_layout.addWidget(project_desc_label, alignment=Qt.AlignLeft)
        self.project_desc_input = QTextEdit()
        # self.project_desc_input.setStyleSheet("background-color: #333; padding: 10px;")
        main_layout.addWidget(self.project_desc_input)

        # 项目文件路径选择
        path_layout = QHBoxLayout()
        self.project_path_input = QLineEdit()
        # self.project_path_input.setStyleSheet("background-color: #333; padding: 10px;")
        path_layout.addWidget(self.project_path_input)
        browse_button = QPushButton("浏览...")
        # browse_button.setStyleSheet("background-color: #444; padding: 10px;")
        browse_button.clicked.connect(self.browse_files)
        path_layout.addWidget(browse_button)
        main_layout.addLayout(path_layout)

        # 复选框
        self.checkbox = QCheckBox("保存对应于项目的图像路径")
        self.checkbox.setStyleSheet("font-size: 16px;")
        main_layout.addWidget(self.checkbox)

        # 底部按钮
        button_layout = QHBoxLayout()
        cancel_button = QPushButton("取消")
        # cancel_button.setStyleSheet("background-color: #444; padding: 10px;")
        button_layout.addWidget(cancel_button)
        create_button = QPushButton("创建项目")
        # create_button.setStyleSheet("background-color: #444; padding: 10px;")
        button_layout.addWidget(create_button)
        main_layout.addLayout(button_layout)

    def browse_files(self):
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getSaveFileName(self, "选择文件路径", "", "All Files (*);;Text Files (*.txt)", options=options)
        if file_path:
            self.project_path_input.setText(file_path)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = NewProjectWidget()
    window.show()
    sys.exit(app.exec_())