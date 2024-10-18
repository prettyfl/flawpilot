from PyQt5 import QtCore, QtGui, QtWidgets

class SettingWidget(QtWidgets.QDialog):  # 继承自 QDialog
    def __init__(self):
        super().__init__()
        self.setupUi()

    def setupUi(self):
        self.setObjectName("SettingWidget")
        self.resize(400, 600)

        # 主布局
        main_layout = QtWidgets.QVBoxLayout(self)

        # 语言选择
        self.language_layout = QtWidgets.QHBoxLayout()
        self.label_language = QtWidgets.QLabel("语言:")
        self.combo_language = QtWidgets.QComboBox()
        self.combo_language.addItem("简体中文 (zh_CN)")
        self.combo_language.addItem("英语 (en_US)")
        self.language_layout.addWidget(self.label_language)
        self.language_layout.addWidget(self.combo_language)
        main_layout.addLayout(self.language_layout)

        # 默认项目文件夹
        self.folder_layout = QtWidgets.QHBoxLayout()
        self.label_folder = QtWidgets.QLabel("默认项目文件夹:")
        self.input_folder = QtWidgets.QLineEdit()
        self.input_folder.setPlaceholderText("C:/Users/huste/Documents")
        self.btnBrowse = QtWidgets.QPushButton("浏览")
        self.btnBrowse.clicked.connect(self.browse_folder)
        self.folder_layout.addWidget(self.label_folder)
        self.folder_layout.addWidget(self.input_folder)
        self.folder_layout.addWidget(self.btnBrowse)
        main_layout.addLayout(self.folder_layout)

        # 最近项目的最大数量
        self.max_projects_layout = QtWidgets.QHBoxLayout()
        self.label_max_projects = QtWidgets.QLabel("最近项目的最大数量:")
        self.spin_max_projects = QtWidgets.QSpinBox()
        self.spin_max_projects.setRange(1, 100)
        self.spin_max_projects.setValue(20)
        self.max_projects_layout.addWidget(self.label_max_projects)
        self.max_projects_layout.addWidget(self.spin_max_projects)
        main_layout.addLayout(self.max_projects_layout)

        # 显示关于启动时刷新的提示
        self.show_startup_message_layout = QtWidgets.QHBoxLayout()
        self.label_show_startup_message = QtWidgets.QLabel("显示关于启动时刷新的提示:")
        self.switch_show_startup_message = QtWidgets.QCheckBox()
        self.show_startup_message_layout.addWidget(self.label_show_startup_message)
        self.show_startup_message_layout.addWidget(self.switch_show_startup_message)
        main_layout.addLayout(self.show_startup_message_layout)

        # 其他设置
        settings = [
            ("标注区域不透明度 [%]", 100),
            ("图像亮度 [%]", 71),
            ("图像对比度 [%]", 19),
            ("图像饱和度 [%]", 25),
            ("图像缩略图上标注类名称的宽度", 80),
            ("线框数", 4)
        ]

        for label_text, default_value in settings:
            self.add_setting_slider(main_layout, label_text, default_value)

        # 关闭按钮
        self.btnClose = QtWidgets.QPushButton("关闭")
        self.btnClose.clicked.connect(self.close)
        main_layout.addWidget(self.btnClose)

    def add_setting_slider(self, layout, label_text, default_value):
        setting_layout = QtWidgets.QHBoxLayout()
        label = QtWidgets.QLabel(label_text)
        slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        slider.setRange(0, 100)
        slider.setValue(default_value)
        value_label = QtWidgets.QLabel(str(default_value))

        slider.valueChanged.connect(lambda value: value_label.setText(str(value)))

        setting_layout.addWidget(label)
        setting_layout.addWidget(slider)
        setting_layout.addWidget(value_label)
        layout.addLayout(setting_layout)

    def browse_folder(self):
        options = QtWidgets.QFileDialog.Options()
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "选择文件夹", "", options=options)
        if folder:
            self.input_folder.setText(folder)

if __name__ == "__main__":
    import sys
    app = QtWidgets.QApplication(sys.argv)
    window = SettingWidget()
    window.show()
    sys.exit(app.exec_())