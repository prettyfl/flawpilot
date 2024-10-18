from PyQt5 import QtCore, QtGui, QtWidgets
import PyQt5.QtWidgets
from PyQt5.QtCore import Qt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import numpy as np

class ExportWidget(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setupUi()

    def setupUi(self):
        self.setObjectName("ExportWidget")
        self.resize(1920, 1080)

        self.left_container = QtWidgets.QWidget()
        left_layout = QtWidgets.QVBoxLayout(self.left_container)

        # 导出设备
        self.groupBox_export_device = QtWidgets.QGroupBox("导出设备")
        self.layout_export_device = QtWidgets.QVBoxLayout(self.groupBox_export_device)

        self.device_selection_layout = QtWidgets.QHBoxLayout()
        self.label_device = QtWidgets.QLabel("选择设备:")
        self.combo_device = QtWidgets.QComboBox()
        self.combo_device.addItem("CPU 11th Gen Intel(R) Core(TM) i9-11900K @ 3.50GHz")
        self.combo_device.addItem("GPU NVIDIA GeForce RTX 3090")
        self.combo_device.addItem("GPU NVIDIA GeForce RTX 3080")
        self.device_selection_layout.addWidget(self.label_device)
        self.device_selection_layout.addWidget(self.combo_device)
        self.device_selection_layout.addStretch()
        self.layout_export_device.addLayout(self.device_selection_layout)
        left_layout.addWidget(self.groupBox_export_device)

        # 模型参数
        self.groupBox_model_params = QtWidgets.QGroupBox("导出模型")
        self.layout_model_params = QtWidgets.QVBoxLayout(self.groupBox_model_params)

        self.model_selection_layout = QtWidgets.QHBoxLayout()
        self.label_model_name = QtWidgets.QLabel("模型名称:")
        self.input_model_name = QtWidgets.QComboBox()
        self.input_model_name.addItem("DeeplabV3Plus")
        self.input_model_name.addItem("UNet")
        self.model_selection_layout.addWidget(self.label_model_name)
        self.model_selection_layout.addWidget(self.input_model_name)
        self.model_selection_layout.addStretch()

        self.layout_model_params.addLayout(self.model_selection_layout)
        left_layout.addWidget(self.groupBox_model_params)

        # 批次大小输入
        self.batch_size_layout = QtWidgets.QHBoxLayout()
        self.label_batch_size = QtWidgets.QLabel("批次大小:")
        self.input_batch_size = QtWidgets.QSpinBox()
        self.input_batch_size.setRange(1, 100)
        self.batch_size_layout.addWidget(self.label_batch_size)
        self.batch_size_layout.addWidget(self.input_batch_size)
        self.batch_size_layout.addStretch()
        self.layout_model_params.addLayout(self.batch_size_layout)

        # 导出路径
        self.export_path_layout = QtWidgets.QHBoxLayout()
        self.label_export_path = QtWidgets.QLabel("导出路径:")
        self.input_export_path = QtWidgets.QLineEdit()
        self.input_export_path.setPlaceholderText("请选择导出路径")
        self.btnBrowse = QtWidgets.QPushButton("浏览")
        self.btnBrowse.clicked.connect(self.browse_export_path)
        self.export_path_layout.addWidget(self.label_export_path)
        self.export_path_layout.addWidget(self.input_export_path)
        self.export_path_layout.addWidget(self.btnBrowse)
        self.layout_model_params.addLayout(self.export_path_layout)

        left_layout.addWidget(self.groupBox_model_params)

        # 确认按钮
        self.btnConfirm = QtWidgets.QPushButton("确认")
        self.btnConfirm.clicked.connect(self.confirm_export)
        left_layout.addWidget(self.btnConfirm)
        left_layout.addStretch()

        self.right_container = QtWidgets.QWidget()
        self.charts_layout = QtWidgets.QVBoxLayout(self.right_container)

        self.train_fig = Figure(figsize=(4, 3), dpi=100)
        ax1 = self.train_fig.add_subplot(111)
        x = np.linspace(0, 10, 100)
        y = np.sin(x)
        ax1.plot(x, y)
        self.train_canvas = FigureCanvas(self.train_fig)
        self.charts_layout.addWidget(self.train_canvas)

        self.valid_fig = Figure(figsize=(4, 3), dpi=100)
        ax2 = self.valid_fig.add_subplot(111)
        y = np.cos(x)
        ax2.plot(x, y)
        self.valid_canvas = FigureCanvas(self.valid_fig)
        self.charts_layout.addWidget(self.valid_canvas)

        self.splitter = QtWidgets.QSplitter(Qt.Horizontal)
        self.splitter.addWidget(self.left_container)
        self.splitter.addWidget(self.right_container)
        self.splitter.setSizes([250, 1000])

        self.main_layout = QtWidgets.QVBoxLayout(self)
        self.main_layout.addWidget(self.splitter)

    def browse_export_path(self):
        options = QtWidgets.QFileDialog.Options()
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "选择导出路径", "", "All Files (*)", options=options)
        if path:
            self.input_export_path.setText(path)

    def confirm_export(self):
        model_name = self.input_model_name.currentText()
        batch_size = self.input_batch_size.value()
        export_path = self.input_export_path.text()
        selected_device = self.combo_device.currentText()
        print(f"模型名称: {model_name}, 批次大小: {batch_size}, 导出路径: {export_path}, 选择的设备: {selected_device}")

if __name__ == "__main__":
    import sys
    app = QtWidgets.QApplication(sys.argv)
    window = ExportWidget()
    window.show()
    sys.exit(app.exec_())