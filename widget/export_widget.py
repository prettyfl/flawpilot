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
        self.train_metrics = None  # 存储训练指标
        
    def set_train_metrics(self, metrics):
        """
        设置训练阶段获得的性能指标
        Args:
            metrics: 训练阶段的性能指标字典
        """
        self.train_metrics = metrics
        self.update_metrics(self.train_metrics)
        
    def update_metrics(self, metrics_dict=None):
        """
        更新性能指标表格的值
        Args:
            metrics_dict: 包含性能指标的字典
        """
        try:
            if metrics_dict is None:
                metrics_dict = self.train_metrics
            
            if metrics_dict is None:
                # 如果没有提供指标，清空所有值
                for row in range(3):
                    self.metrics_table.setItem(row, 1, QtWidgets.QTableWidgetItem(""))
                    self.metrics_table.setItem(row, 3, QtWidgets.QTableWidgetItem(""))
                return

            # 更新指标值
            metrics_mapping = {
                (0, 1): ('accuracy', '准确率'),
                (1, 1): ('precision', '精确率'),
                (2, 1): ('recall', '召回率'),
                (0, 3): ('f1_score', 'F1分数'),
                (1, 3): ('miss_rate', '漏检率'),
                (2, 3): ('false_alarm_rate', '错检率')
            }

            for (row, col), (key, name) in metrics_mapping.items():
                if key in metrics_dict:
                    value = metrics_dict[key]
                    formatted_value = f"{value:.2%}" if isinstance(value, float) else str(value)
                    item = QtWidgets.QTableWidgetItem(formatted_value)
                    item.setTextAlignment(Qt.AlignCenter)
                    self.metrics_table.setItem(row, col, item)
                    
        except Exception as e:
            self.log_text.append(f"更新性能指标失败: {str(e)}")

    def setupUi(self):
        self.setObjectName("ExportWidget")
        self.resize(1200, 800)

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
        self.groupBox_model_params = QtWidgets.QGroupBox("模型配置")
        self.layout_model_params = QtWidgets.QVBoxLayout(self.groupBox_model_params)

        # 添加模型格式选择
        self.format_layout = QtWidgets.QHBoxLayout()
        self.label_format = QtWidgets.QLabel("导出格式:")
        self.combo_format = QtWidgets.QComboBox()
        self.combo_format.addItems(["ONNX", "TorchScript", "TensorRT"])
        self.format_layout.addWidget(self.label_format)
        self.format_layout.addWidget(self.combo_format)
        self.format_layout.addStretch()
        self.layout_model_params.addLayout(self.format_layout)

        # 添加量化选项
        self.quant_layout = QtWidgets.QHBoxLayout()
        self.check_quantization = QtWidgets.QCheckBox("启用量化")
        self.combo_quant_type = QtWidgets.QComboBox()
        self.combo_quant_type.addItems(["INT8", "FP16", "Dynamic"])
        self.combo_quant_type.setEnabled(False)
        self.check_quantization.stateChanged.connect(
            lambda state: self.combo_quant_type.setEnabled(state == Qt.Checked)
        )
        self.quant_layout.addWidget(self.check_quantization)
        self.quant_layout.addWidget(self.combo_quant_type)
        self.quant_layout.addStretch()
        self.layout_model_params.addLayout(self.quant_layout)

        # 添加ONNX配置选项
        self.onnx_config = QtWidgets.QGroupBox("ONNX配置")
        self.onnx_layout = QtWidgets.QVBoxLayout(self.onnx_config)
        
        self.input_shape_layout = QtWidgets.QHBoxLayout()
        self.label_input_shape = QtWidgets.QLabel("输入尺寸:")
        self.input_height = QtWidgets.QSpinBox()
        self.input_width = QtWidgets.QSpinBox()
        self.input_height.setRange(1, 4096)
        self.input_width.setRange(1, 4096)
        self.input_height.setValue(640)
        self.input_width.setValue(640)
        self.input_shape_layout.addWidget(self.label_input_shape)
        self.input_shape_layout.addWidget(self.input_height)
        self.input_shape_layout.addWidget(self.input_width)
        self.onnx_layout.addLayout(self.input_shape_layout)
        
        self.check_dynamic = QtWidgets.QCheckBox("动态批次大小")
        self.onnx_layout.addWidget(self.check_dynamic)
        self.layout_model_params.addWidget(self.onnx_config)

        # 添加性能评估部分
        self.groupBox_metrics = QtWidgets.QGroupBox("性能指标")
        self.metrics_layout = QtWidgets.QVBoxLayout(self.groupBox_metrics)
        
        # 创建3行2列的表格布局
        self.metrics_table = QtWidgets.QTableWidget(3, 4)  # 3行4列
        self.metrics_table.setHorizontalHeaderLabels(["指标", "值", "指标", "值"])

        # 设置左侧三个指标
        self.metrics_table.setItem(0, 0, QtWidgets.QTableWidgetItem("准确率"))
        self.metrics_table.setItem(1, 0, QtWidgets.QTableWidgetItem("精确率"))
        self.metrics_table.setItem(2, 0, QtWidgets.QTableWidgetItem("召回率"))

        # 设置右侧三个指标
        self.metrics_table.setItem(0, 2, QtWidgets.QTableWidgetItem("F1分数"))
        self.metrics_table.setItem(1, 2, QtWidgets.QTableWidgetItem("漏检率"))
        self.metrics_table.setItem(2, 2, QtWidgets.QTableWidgetItem("错检率"))

        # 设置表格样式
        self.metrics_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.metrics_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)  # 设置为只读
        self.metrics_table.verticalHeader().setVisible(False)  # 隐藏行号

        # 将表格添加到布局中
        self.metrics_layout.addWidget(self.metrics_table)
        left_layout.addWidget(self.groupBox_metrics)

        # 添加导出选项
        self.export_options = QtWidgets.QGroupBox("导出选项")
        self.export_options_layout = QtWidgets.QVBoxLayout(self.export_options)
        
        self.check_export_train = QtWidgets.QCheckBox("导出训练日志")
        self.check_export_valid = QtWidgets.QCheckBox("导出验证结果")
        self.check_export_config = QtWidgets.QCheckBox("导出模型配置")
        
        self.export_options_layout.addWidget(self.check_export_train)
        self.export_options_layout.addWidget(self.check_export_valid)
        self.export_options_layout.addWidget(self.check_export_config)
        left_layout.addWidget(self.export_options)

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

        # 添加导出进度条
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setValue(0)
        left_layout.addWidget(self.progress_bar)

        # 添加日志记录和查看功能
        self.log_group = QtWidgets.QGroupBox("导出日志")
        self.log_layout = QtWidgets.QVBoxLayout(self.log_group)
        self.log_text = QtWidgets.QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_layout.addWidget(self.log_text)
        left_layout.addWidget(self.log_group)

        # 添加模型压缩选项
        self.compress_layout = QtWidgets.QHBoxLayout()
        self.check_compress = QtWidgets.QCheckBox("启用模型压缩")
        self.combo_compress_type = QtWidgets.QComboBox()
        self.combo_compress_type.addItems(["ZIP", "TAR.GZ"])
        self.combo_compress_type.setEnabled(False)
        self.check_compress.stateChanged.connect(
            lambda state: self.combo_compress_type.setEnabled(state == Qt.Checked)
        )
        self.compress_layout.addWidget(self.check_compress)
        self.compress_layout.addWidget(self.combo_compress_type)
        self.compress_layout.addStretch()
        self.layout_model_params.addLayout(self.compress_layout)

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
        try:
            self.progress_bar.setValue(0)
            self.log_text.clear()
            self.log_text.append("开始导出...")

            export_config = {
                "model_name": self.input_model_name.currentText(),
                "export_format": self.combo_format.currentText(),
                "batch_size": self.input_batch_size.value(),
                "export_path": self.input_export_path.text(),
                "device": self.combo_device.currentText(),
                "quantization": {
                    "enabled": self.check_quantization.isChecked(),
                    "type": self.combo_quant_type.currentText()
                },
                "input_shape": (self.input_height.value(), self.input_width.value()),
                "dynamic_batch": self.check_dynamic.isChecked(),
                "export_options": {
                    "train_log": self.check_export_train.isChecked(),
                    "valid_results": self.check_export_valid.isChecked(),
                    "model_config": self.check_export_config.isChecked()
                },
                "compress": {
                    "enabled": self.check_compress.isChecked(),
                    "type": self.combo_compress_type.currentText()
                }
            }
            
            # 这里添加实际的导出逻辑
            self.export_model(export_config)
            
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "错误", f"导出失败: {str(e)}")
            self.log_text.append(f"导出失败: {str(e)}")

    def export_model(self, config):
        # 模拟导出过程
        for i in range(1, 101):
            QtCore.QThread.msleep(50)  # 模拟耗时操作
            self.progress_bar.setValue(i)
            self.log_text.append(f"导出进度: {i}%")
        
        # 模拟导出完成
        self.log_text.append("导出完成！")
        if config["compress"]["enabled"]:
            self.log_text.append(f"正在压缩为 {config['compress']['type']} 格式...")
            # 模拟压缩过程
            QtCore.QThread.msleep(500)
            self.log_text.append("压缩完成！")

if __name__ == "__main__":
    import sys
    app = QtWidgets.QApplication(sys.argv)
    window = ExportWidget()
    window.show()
    sys.exit(app.exec_())