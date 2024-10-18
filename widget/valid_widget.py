from PyQt5 import QtCore, QtGui, QtWidgets
import PyQt5.QtWidgets
from PyQt5.QtCore import Qt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import numpy as np

class ValidWidget(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setupUi()

    def setupUi(self):
        self.setObjectName("ValidWidget")
        self.resize(800, 600)

        self.left_container = QtWidgets.QWidget()
        left_layout = QtWidgets.QVBoxLayout(self.left_container)

        # 评估模型区域
        self.groupBox_eval_model = QtWidgets.QGroupBox("评估模型")
        self.layout_eval_model = QtWidgets.QVBoxLayout(self.groupBox_eval_model)

        # 评估模型选择
        self.model_selection_layout = QtWidgets.QHBoxLayout()
        self.label_model_selection = QtWidgets.QLabel("选择模型:")
        self.cmbModelSelection = QtWidgets.QComboBox()
        self.cmbModelSelection.addItem("DeeplabV3Plus")
        self.cmbModelSelection.addItem("UNet")
        self.btnReEvaluate = QtWidgets.QPushButton("重新评估")
        self.model_selection_layout.addWidget(self.label_model_selection)
        self.model_selection_layout.addWidget(self.cmbModelSelection)
        self.model_selection_layout.addWidget(self.btnReEvaluate)
        self.model_selection_layout.addStretch()
        self.layout_eval_model.addLayout(self.model_selection_layout)

        # 评估参数
        self.iou_layout = QtWidgets.QHBoxLayout()
        self.label_iou_threshold = QtWidgets.QLabel("交并比 (IOU):")
        self.input_iou_threshold = QtWidgets.QDoubleSpinBox()
        self.input_iou_threshold.setDecimals(2)
        self.input_iou_threshold.setRange(0.0, 1.0)
        self.input_iou_threshold.setValue(0.0)
        self.iou_layout.addWidget(self.label_iou_threshold)
        self.iou_layout.addWidget(self.input_iou_threshold)
        self.iou_layout.addStretch()
        self.layout_eval_model.addLayout(self.iou_layout)

        self.confidence_threshold_layout = QtWidgets.QHBoxLayout()
        self.label_confidence_threshold = QtWidgets.QLabel("置信度阈值:")
        self.input_confidence_threshold = QtWidgets.QDoubleSpinBox()
        self.input_confidence_threshold.setDecimals(2)
        self.input_confidence_threshold.setRange(0.0, 1.0)
        self.input_confidence_threshold.setValue(0.0)
        self.confidence_threshold_layout.addWidget(self.label_confidence_threshold)
        self.confidence_threshold_layout.addWidget(self.input_confidence_threshold)
        self.confidence_threshold_layout.addStretch()
        self.layout_eval_model.addLayout(self.confidence_threshold_layout)

        # 模型评估结果
        self.result_layout = QtWidgets.QVBoxLayout()
        self.label_eval_result = QtWidgets.QLabel("评估结果:")
        self.text_eval_result = QtWidgets.QTextEdit()
        self.text_eval_result.setReadOnly(True)
        self.result_layout.addWidget(self.label_eval_result)
        self.result_layout.addWidget(self.text_eval_result)
        self.layout_eval_model.addLayout(self.result_layout)

        # 进度条
        self.progress_layout = QtWidgets.QHBoxLayout()
        self.label_progress = QtWidgets.QLabel("完成进度:")
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setValue(0)
        self.progress_layout.addWidget(self.label_progress)
        self.progress_layout.addWidget(self.progress_bar)
        self.layout_eval_model.addLayout(self.progress_layout)

        # 预览测试图片
        self.preview_layout = QtWidgets.QHBoxLayout()
        self.label_preview = QtWidgets.QLabel("预览测试图片:")
        self.btnPreviewImage = QtWidgets.QPushButton("预览")
        self.preview_layout.addWidget(self.label_preview)
        self.preview_layout.addWidget(self.btnPreviewImage)
        self.preview_layout.addStretch()
        self.layout_eval_model.addLayout(self.preview_layout)

        # 保存模型选项
        self.save_model_layout = QtWidgets.QHBoxLayout()
        self.checkbox_save_model = QtWidgets.QCheckBox("是否保存为预训练模型")
        self.btnSaveModel = QtWidgets.QPushButton("保存模型")
        self.save_model_layout.addWidget(self.checkbox_save_model)
        self.save_model_layout.addWidget(self.btnSaveModel)
        self.save_model_layout.addStretch()
        self.layout_eval_model.addLayout(self.save_model_layout)

        # 添加评估模型组到主布局
        left_layout.addWidget(self.groupBox_eval_model)
        left_layout.addStretch()

        # 设置按钮的信号与槽
        self.btnReEvaluate.clicked.connect(self.re_evaluate)
        self.btnPreviewImage.clicked.connect(self.preview_image)
        self.btnSaveModel.clicked.connect(self.save_model)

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


    def re_evaluate(self):
        self.text_eval_result.append("重新评估模型...")

    def preview_image(self):
        self.text_eval_result.append("预览测试图片...")

    def save_model(self):
        if self.checkbox_save_model.isChecked():
            self.text_eval_result.append("保存为预训练模型...")
        else:
            self.text_eval_result.append("不保存为预训练模型...")

if __name__ == "__main__":
    import sys
    app = QtWidgets.QApplication(sys.argv)
    window = ValidWidget()
    window.show()
    sys.exit(app.exec_())