from PyQt5 import QtCore, QtGui, QtWidgets
import PyQt5.QtWidgets
from PyQt5.QtCore import Qt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import numpy as np

class DatasetWidget(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setupUi()

    def setupUi(self):
        self.setObjectName("DatasetWidget")
        self.resize(800, 600)

        self.left_container = QtWidgets.QWidget()
        left_layout = QtWidgets.QVBoxLayout(self.left_container)

        self.groupBox_info = QtWidgets.QGroupBox("数据集信息")
        self.layout_info = QtWidgets.QVBoxLayout(self.groupBox_info)

        for i in range(3):
            label = QtWidgets.QLabel(f"TextLabel {i + 1}")
            self.layout_info.addWidget(label)

        self.groupBox_analysis = QtWidgets.QGroupBox("数据分析")
        self.layout_analysis = QtWidgets.QVBoxLayout(self.groupBox_analysis)

        self.checkbox = QtWidgets.QCheckBox("数据集已切分，您可以重新切分")
        self.layout_analysis.addWidget(self.checkbox)

        self.button_split = QtWidgets.QPushButton("重新切分")
        self.layout_analysis.addWidget(self.button_split)

        self.groupBox_labels = QtWidgets.QGroupBox("全部标签")
        self.layout_labels = QtWidgets.QVBoxLayout(self.groupBox_labels)

        self.label_class_distribution = QtWidgets.QLabel("类别分布图")
        self.layout_labels.addWidget(self.label_class_distribution)

        self.label_preview = QtWidgets.QLabel()
        self.label_preview.setFixedSize(400, 300)
        self.label_preview.setStyleSheet("background-color: lightgray;")
        self.layout_labels.addWidget(self.label_preview)

        self.groupBox_preview = QtWidgets.QGroupBox("数据预览")
        self.layout_preview = QtWidgets.QVBoxLayout(self.groupBox_preview)

        self.label_preview_info = QtWidgets.QLabel("提示：三个数据集相加必须为100%，测试集可为0，验证集不可为0")
        self.layout_preview.addWidget(self.label_preview_info)

        self.text_edit = QtWidgets.QTextEdit()
        self.layout_preview.addWidget(self.text_edit)

        left_layout.addWidget(self.groupBox_info)
        left_layout.addWidget(self.groupBox_analysis)
        left_layout.addWidget(self.groupBox_labels)
        left_layout.addWidget(self.groupBox_preview)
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

if __name__ == "__main__":
    import sys
    app = QtWidgets.QApplication(sys.argv)
    window = DatasetWidget()
    window.show()
    sys.exit(app.exec_())