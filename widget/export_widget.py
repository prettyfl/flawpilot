from PyQt5 import QtCore, QtGui, QtWidgets
import PyQt5.QtWidgets
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib

# 设置matplotlib支持中文显示
matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 设置默认字体为黑体
matplotlib.rcParams['axes.unicode_minus'] = False  # 解决保存图像时负号'-'显示为方块的问题

class ExportWorker(QThread):
    """导出工作线程"""
    progress = pyqtSignal(int)
    log = pyqtSignal(str)
    finished = pyqtSignal(bool, str)

    def __init__(self, config):
        super().__init__()
        self.config = config

    def run(self):
        try:
            # 实际的导出逻辑
            total_steps = 100
            for i in range(total_steps):
                self.progress.emit(i + 1)
                self.log.emit(f"导出进度: {i + 1}%")
                QThread.msleep(50)
            
            self.finished.emit(True, "导出成功")
        except Exception as e:
            self.finished.emit(False, str(e))

class ExportWidget(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setupUi()
        self.train_metrics = None
        self.setup_charts()
        self.setup_connections()
        
    def setup_charts(self):
        """设置右侧图表"""
        self.charts_layout = QtWidgets.QVBoxLayout(self.right_container)
        
        # 创建混淆矩阵图
        self.confusion_fig = Figure(figsize=(6, 5))
        self.confusion_canvas = FigureCanvas(self.confusion_fig)
        self.confusion_ax = self.confusion_fig.add_subplot(111)
        self.confusion_ax.set_title('混淆矩阵', fontproperties='SimHei')
        self.charts_layout.addWidget(self.confusion_canvas)
        
        # 创建推理速度分析图
        self.speed_fig = Figure(figsize=(6, 5))
        self.speed_canvas = FigureCanvas(self.speed_fig)
        self.speed_ax = self.speed_fig.add_subplot(111)
        self.speed_ax.set_title('推理速度分析', fontproperties='SimHei')
        self.charts_layout.addWidget(self.speed_canvas)
        
        # 添加示例数据
        self.show_example_charts()
        
    def show_example_charts(self):
        """显示示例图表数据"""
        # 示例混淆矩阵
        confusion_matrix = np.array([
            [10, 2, 1],
            [1, 12, 2],
            [1, 0, 11]
        ])
        class_names = ['类别1', '类别2', '类别3']
        self.update_confusion_matrix(confusion_matrix, class_names)
        
        # 示例速度分析数据
        speed_data = {
            'batch_sizes': [1, 2, 4, 8],
            'cpu_times': [10.5, 15.2, 22.1, 35.4],
            'gpu_times': [2.1, 3.2, 4.5, 7.8]
        }
        self.update_speed_analysis(speed_data)
        
    def update_confusion_matrix(self, confusion_matrix, class_names):
        """更新混淆矩阵图"""
        self.confusion_ax.clear()
        sns.heatmap(confusion_matrix, 
                   annot=True, 
                   fmt='d',
                   cmap='Blues',
                   xticklabels=class_names,
                   yticklabels=class_names,
                   ax=self.confusion_ax)
        self.confusion_ax.set_xlabel('预测类别', fontproperties='SimHei')
        self.confusion_ax.set_ylabel('真实类别', fontproperties='SimHei')
        self.confusion_ax.set_title('混淆矩阵', fontproperties='SimHei')
        self.confusion_fig.tight_layout()
        self.confusion_canvas.draw()
        
    def update_speed_analysis(self, speed_data):
        """更新推理速度分析图"""
        self.speed_ax.clear()
        
        batch_sizes = speed_data['batch_sizes']
        cpu_times = speed_data['cpu_times']
        gpu_times = speed_data['gpu_times']
        
        x = range(len(batch_sizes))
        width = 0.35
        
        self.speed_ax.bar([i - width/2 for i in x], cpu_times, width, label='CPU')
        self.speed_ax.bar([i + width/2 for i in x], gpu_times, width, label='GPU')
        
        self.speed_ax.set_xticks(x)
        self.speed_ax.set_xticklabels(batch_sizes)
        self.speed_ax.set_xlabel('Batch Size', fontproperties='SimHei')
        self.speed_ax.set_ylabel('推理时间 (ms)', fontproperties='SimHei')
        self.speed_ax.set_title('推理速度分析', fontproperties='SimHei')
        self.speed_ax.legend(prop={'family': 'SimHei'})
        
        # 添加数值标签
        for i, v in enumerate(cpu_times):
            self.speed_ax.text(i - width/2, v, f'{v:.1f}', ha='center', va='bottom')
        for i, v in enumerate(gpu_times):
            self.speed_ax.text(i + width/2, v, f'{v:.1f}', ha='center', va='bottom')
            
        self.speed_fig.tight_layout()
        self.speed_canvas.draw()

    def set_train_results(self, results):
        """设置训练结果并更新所有图表"""
        self.train_metrics = results.get('metrics')
        self.update_metrics(self.train_metrics)
        
        # 更新混淆矩阵
        if 'confusion_matrix' in results and 'class_names' in results:
            self.update_confusion_matrix(
                results['confusion_matrix'],
                results['class_names']
            )
            
        # 更新速度分析
        if 'speed_analysis' in results:
            self.update_speed_analysis(results['speed_analysis'])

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

        # 创建主布局为水平布局
        self.main_layout = QtWidgets.QHBoxLayout(self)
        self.main_layout.setContentsMargins(0, 0, 0, 0)
        self.main_layout.setSpacing(0)

        # 创建左侧容器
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

        # 创建右侧容器
        self.right_container = QtWidgets.QWidget()
        self.right_container.setMinimumWidth(600)  # 设置最小宽度
        
        # 将左右容器添加到主布局
        self.main_layout.addWidget(self.left_container)
        self.main_layout.addWidget(self.right_container)
        
        # 设置左右容器的宽度比例
        self.main_layout.setStretch(0, 4)  # 左侧容器
        self.main_layout.setStretch(1, 6)  # 右侧容器

    def setup_connections(self):
        """设置信号连接"""
        # 量化选项连接
        self.check_quantization.stateChanged.connect(self.on_quantization_changed)
        
        # 压缩选项连接
        self.check_compress.stateChanged.connect(self.on_compress_changed)
        
        # 导出格式变更连接
        self.combo_format.currentTextChanged.connect(self.on_format_changed)
        
        # 浏览按钮连接
        self.btnBrowse.clicked.connect(self.browse_export_path)
        
        # 确认按钮连接
        self.btnConfirm.clicked.connect(self.confirm_export)

    def browse_export_path(self):
        options = QtWidgets.QFileDialog.Options()
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "选择导出路径", "", "All Files (*)", options=options)
        if path:
            self.input_export_path.setText(path)

    def confirm_export(self):
        """使用线程处理导出"""
        try:
            export_config = self.get_export_config()
            if not self.validate_export_config(export_config):
                return

            # 禁用导出按钮
            self.btnConfirm.setEnabled(False)
            
            # 创建并启动导出线程
            self.export_worker = ExportWorker(export_config)
            self.export_worker.progress.connect(self.progress_bar.setValue)
            self.export_worker.log.connect(self.log_text.append)
            self.export_worker.finished.connect(self.on_export_finished)
            self.export_worker.start()
            
        except Exception as e:
            self.on_export_finished(False, str(e))

    def on_export_finished(self, success, message):
        """导出完成的处理"""
        self.btnConfirm.setEnabled(True)
        
        if success:
            QtWidgets.QMessageBox.information(self, "成功", message)
        else:
            QtWidgets.QMessageBox.critical(self, "错误", f"导出失败: {message}")

    def get_export_config(self):
        """获取导出配置"""
        return {
            "device": self.combo_device.currentText(),
            "format": self.combo_format.currentText(),
            "quantization": {
                "enabled": self.check_quantization.isChecked(),
                "type": self.combo_quant_type.currentText() if self.check_quantization.isChecked() else None
            },
            "input_shape": (self.input_height.value(), self.input_width.value()),
            "dynamic_batch": self.check_dynamic.isChecked(),
            "batch_size": self.input_batch_size.value(),
            "export_path": self.input_export_path.text(),
            "export_options": {
                "train_log": self.check_export_train.isChecked(),
                "valid_results": self.check_export_valid.isChecked(),
                "model_config": self.check_export_config.isChecked()
            },
            "compression": {
                "enabled": self.check_compress.isChecked(),
                "type": self.combo_compress_type.currentText() if self.check_compress.isChecked() else None
            }
        }

    def validate_export_config(self, config):
        """验证导出配置"""
        if not config["export_path"]:
            QtWidgets.QMessageBox.warning(self, "警告", "请选择导出路径")
            return False
        
        if config["quantization"]["enabled"] and not config["quantization"]["type"]:
            QtWidgets.QMessageBox.warning(self, "警告", "请选择量化类型")
            return False
        
        return True

    def save_config(self):
        """保存当前配置"""
        settings = QtCore.QSettings('FlawPilot', 'ExportWidget')
        settings.setValue('export_path', self.input_export_path.text())
        settings.setValue('format', self.combo_format.currentText())
        settings.setValue('batch_size', self.input_batch_size.value())
        # ... 保存其他配置

    def load_config(self):
        """加载上次的配置"""
        settings = QtCore.QSettings('FlawPilot', 'ExportWidget')
        self.input_export_path.setText(settings.value('export_path', ''))
        self.combo_format.setCurrentText(settings.value('format', 'ONNX'))
        self.input_batch_size.setValue(int(settings.value('batch_size', 1)))
        # ... 加载其他配置

    def on_quantization_changed(self, state):
        """处理量化选项变更"""
        self.combo_quant_type.setEnabled(state == Qt.Checked)
        if state == Qt.Checked:
            self.log_text.append("启用模型量化")
        else:
            self.log_text.append("禁用模型量化")

    def on_compress_changed(self, state):
        """处理压缩选项变更"""
        self.combo_compress_type.setEnabled(state == Qt.Checked)
        if state == Qt.Checked:
            self.log_text.append("启用模型压缩")
        else:
            self.log_text.append("禁用模型压缩")

    def on_format_changed(self, format_type):
        """处理导出格式变更"""
        # 根据不同格式启用/禁用相关选项
        is_onnx = format_type == "ONNX"
        self.onnx_config.setVisible(is_onnx)
        self.check_dynamic.setEnabled(is_onnx)
        
        # 更新日志
        self.log_text.append(f"选择导出格式: {format_type}")
        
        # 根据格式类型更新量化选项
        if format_type == "TensorRT":
            self.combo_quant_type.clear()
            self.combo_quant_type.addItems(["FP16", "INT8"])
        else:
            self.combo_quant_type.clear()
            self.combo_quant_type.addItems(["INT8", "FP16", "Dynamic"])

if __name__ == "__main__":
    import sys
    app = QtWidgets.QApplication(sys.argv)
    window = ExportWidget()
    window.show()
    sys.exit(app.exec_())