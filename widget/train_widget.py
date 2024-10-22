from PyQt5 import QtCore, QtGui, QtWidgets
import PyQt5.QtWidgets
from PyQt5.QtCore import Qt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import numpy as np

class TrainWidget(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setupUi()

    def setupUi(self):
        self.setObjectName("TrainWidget")
        self.resize(1280, 800)

        self.left_container = QtWidgets.QWidget()
        setting_layout = QtWidgets.QVBoxLayout(self.left_container)

        # 参数配置区域
        self.groupBox_params = QtWidgets.QGroupBox("模型配置")
        self.layout_params = QtWidgets.QVBoxLayout(self.groupBox_params)

        # 模型选择
        self.model_selection_layout = QtWidgets.QHBoxLayout()
        self.model_label = QtWidgets.QLabel("模型选择:")
        self.cmbModelSelection = QtWidgets.QComboBox()
        self.cmbModelSelection.addItem("DeepLabV3Plus")
        self.cmbModelSelection.addItem("Yolo11")
        self.model_selection_layout.addWidget(self.model_label)
        self.model_selection_layout.addWidget(self.cmbModelSelection)
        self.model_selection_layout.addStretch()
        self.layout_params.addLayout(self.model_selection_layout)

        # 选择backbone
        self.backbone_selection_layout = QtWidgets.QHBoxLayout()
        self.backbone_label = QtWidgets.QLabel("Backbone:")
        self.cmbBackboneSelection = QtWidgets.QComboBox()
        self.cmbBackboneSelection.addItem("         ")
        self.cmbBackboneSelection.addItem("Mobilenet")
        self.cmbBackboneSelection.addItem("Xception")
        self.backbone_selection_layout.addWidget(self.backbone_label)
        self.backbone_selection_layout.addWidget(self.cmbBackboneSelection)
        self.backbone_selection_layout.addStretch()
        self.layout_params.addLayout(self.backbone_selection_layout)

        # 使用FP
        self.fpn_layout = QtWidgets.QHBoxLayout()
        self.fpn_label = QtWidgets.QLabel("使用FPN:")
        self.fpn_yes = QtWidgets.QRadioButton("是")
        self.fpn_no = QtWidgets.QRadioButton("否")
        self.fpn_layout.addWidget(self.fpn_label)
        self.fpn_layout.addWidget(self.fpn_yes)
        self.fpn_layout.addWidget(self.fpn_no)
        self.fpn_layout.addStretch()
        self.layout_params.addLayout(self.fpn_layout)

        # 图像输入尺寸
        self.groupBox_image_size = QtWidgets.QGroupBox("图像设置")
        self.image_size_layout = QtWidgets.QHBoxLayout()
        self.label_width = QtWidgets.QLabel("输入尺寸:")
        self.input_channel = QtWidgets.QLineEdit()
        self.input_channel.setPlaceholderText("通道数")
        self.input_width = QtWidgets.QLineEdit()
        self.input_width.setPlaceholderText("宽 (px)")
        self.input_height = QtWidgets.QLineEdit()
        self.input_height.setPlaceholderText("高 (px)")
        self.checkbox_aspect_ratio = QtWidgets.QCheckBox("强制等比")

        self.image_size_layout.addWidget(self.label_width)
        self.image_size_layout.addWidget(self.input_channel)
        self.image_size_layout.addWidget(self.input_width)
        self.image_size_layout.addWidget(self.input_height)
        self.image_size_layout.addWidget(self.checkbox_aspect_ratio)
        self.image_size_layout.addStretch()
        self.groupBox_image_size.setLayout(self.image_size_layout)
        self.checkbox_aspect_ratio.stateChanged.connect(self.on_aspect_ratio_changed)

        # 训练参数
        self.groupBox_training = QtWidgets.QGroupBox("优化设置")
        self.layout_training = QtWidgets.QVBoxLayout(self.groupBox_training)

        # 添加 batch size 输入框
        self.batch_size_layout = QtWidgets.QHBoxLayout()
        self.batch_size_label = QtWidgets.QLabel("Batch Size:")
        self.batch_size_input = QtWidgets.QLineEdit()
        self.batch_size_input.setPlaceholderText("32")
        self.batch_size_layout.addWidget(self.batch_size_label)
        self.batch_size_layout.addWidget(self.batch_size_input)
        self.batch_size_layout.addStretch()
        self.layout_training.addLayout(self.batch_size_layout)

        # 添加epochs输入框
        self.epochs_layout = QtWidgets.QHBoxLayout()
        self.epochs_label = QtWidgets.QLabel("Epochs:")
        self.epochs_input = QtWidgets.QLineEdit()
        self.epochs_input.setPlaceholderText("100")
        self.epochs_layout.addWidget(self.epochs_label)
        self.epochs_layout.addWidget(self.epochs_input)
        self.epochs_layout.addStretch()
        self.layout_training.addLayout(self.epochs_layout)

        # 添加迭代次数输入框
        self.iterations_layout = QtWidgets.QHBoxLayout()
        self.iterations_label = QtWidgets.QLabel("迭代次数:")
        self.iterations_input = QtWidgets.QLineEdit()
        self.iterations_input.setPlaceholderText("100")
        self.iterations_layout.addWidget(self.iterations_label)
        self.iterations_layout.addWidget(self.iterations_input)
        self.iterations_layout.addStretch()
        self.layout_training.addLayout(self.iterations_layout)

        self.optimizer_layout = QtWidgets.QHBoxLayout()
        self.optimizer_label = QtWidgets.QLabel("优化器:")
        self.cmbOptimizerSelection = QtWidgets.QComboBox()
        self.cmbOptimizerSelection.addItems(["SGD", "Adam", "RMSprop"])
        self.optimizer_layout.addWidget(self.optimizer_label)
        self.optimizer_layout.addWidget(self.cmbOptimizerSelection)
        self.optimizer_layout.addStretch()
        self.layout_training.addLayout(self.optimizer_layout)

        # 添加学习率输入框
        self.learning_rate_layout = QtWidgets.QHBoxLayout()
        self.learning_rate_label = QtWidgets.QLabel("学习率:")
        self.learning_rate_input = QtWidgets.QLineEdit()
        self.learning_rate_input.setPlaceholderText("0.001")
        self.learning_rate_layout.addWidget(self.learning_rate_label)
        self.learning_rate_layout.addWidget(self.learning_rate_input)
        self.learning_rate_layout.addStretch()
        self.layout_training.addLayout(self.learning_rate_layout)

        # 添加学习率改变策略选择框
        self.lr_schedule_layout = QtWidgets.QHBoxLayout()
        self.lr_schedule_label = QtWidgets.QLabel("学习率策略:")
        self.cmbLRScheduleSelection = QtWidgets.QComboBox()
        self.cmbLRScheduleSelection.addItems(["固定", "Step Decay", "Exponential Decay", "Cosine Annealing"])
        self.lr_schedule_layout.addWidget(self.lr_schedule_label)
        self.lr_schedule_layout.addWidget(self.cmbLRScheduleSelection)
        self.lr_schedule_layout.addStretch()
        self.layout_training.addLayout(self.lr_schedule_layout)

        # 对应的参数输入框
        self.lr_params_layout = QtWidgets.QFormLayout()
        self.step_decay_step_label = QtWidgets.QLabel("Step Size:")
        self.step_decay_step_input = QtWidgets.QLineEdit()
        self.step_decay_step_input.setPlaceholderText("10")
        self.step_decay_rate_label = QtWidgets.QLabel("Decay Rate:")
        self.step_decay_rate_input = QtWidgets.QLineEdit()
        self.step_decay_rate_input.setPlaceholderText("0.1")
        self.lr_params_layout.addRow(self.step_decay_step_label, self.step_decay_step_input)
        self.lr_params_layout.addRow(self.step_decay_rate_label, self.step_decay_rate_input)
        self.lr_schedule_layout.addStretch()
        self.layout_training.addLayout(self.lr_params_layout)

        self.save_interval_layout = QtWidgets.QHBoxLayout()
        self.save_interval_label = QtWidgets.QLabel("保存间隔:")
        self.save_interval_input = QtWidgets.QSpinBox()
        self.save_interval_input.setRange(0, 100)
        self.save_interval_layout.addWidget(self.save_interval_label)
        self.save_interval_layout.addWidget(self.save_interval_input)
        self.save_interval_layout.addStretch()
        self.layout_training.addLayout(self.save_interval_layout)

        self.warmup_start_layout = QtWidgets.QHBoxLayout()
        self.warmup_start_label = QtWidgets.QLabel("Warm up 初始:")
        self.warmup_start_input = QtWidgets.QDoubleSpinBox()
        self.warmup_start_input.setDecimals(3)
        self.warmup_start_input.setRange(0.0, 1.0)
        self.warmup_start_layout.addWidget(self.warmup_start_label)
        self.warmup_start_layout.addWidget(self.warmup_start_input)
        self.warmup_start_layout.addStretch()
        self.layout_training.addLayout(self.warmup_start_layout)

        self.warmup_steps_layout = QtWidgets.QHBoxLayout()
        self.warmup_steps_label = QtWidgets.QLabel("Warm up 步数:")
        self.warmup_steps_input = QtWidgets.QSpinBox()
        self.warmup_steps_input.setRange(0, 1000)
        self.warmup_steps_layout.addWidget(self.warmup_steps_label)
        self.warmup_steps_layout.addWidget(self.warmup_steps_input)
        self.warmup_steps_layout.addStretch()
        self.layout_training.addLayout(self.warmup_steps_layout)

        # 优化策略
        self.groupBox_optimization = QtWidgets.QGroupBox("数据增强")
        self.layout_optimization = QtWidgets.QVBoxLayout(self.groupBox_optimization)

        self.data_augmentation_layout = QtWidgets.QHBoxLayout()
        self.data_augmentation_label = QtWidgets.QLabel("数据增强:")
        self.data_augmentation_checkbox = QtWidgets.QCheckBox("开启")
        self.data_augmentation_layout.addWidget(self.data_augmentation_label)
        self.data_augmentation_layout.addWidget(self.data_augmentation_checkbox)
        self.data_augmentation_layout.addStretch()
        self.layout_optimization.addLayout(self.data_augmentation_layout)

        self.advanced_settings_layout = QtWidgets.QVBoxLayout()
        self.random_flip_layout = QtWidgets.QHBoxLayout()
        self.random_flip_label = QtWidgets.QLabel("随机水平翻转:")
        self.random_flip_yes = QtWidgets.QRadioButton("开")
        self.random_flip_no = QtWidgets.QRadioButton("关")
        self.random_flip_layout.addWidget(self.random_flip_label)
        self.random_flip_layout.addWidget(self.random_flip_yes)
        self.random_flip_layout.addWidget(self.random_flip_no)
        self.random_flip_layout.addStretch()
        self.advanced_settings_layout.addLayout(self.random_flip_layout)

        self.random_brightness_layout = QtWidgets.QHBoxLayout()
        self.random_brightness_label = QtWidgets.QLabel("随机亮度:")
        self.random_brightness_yes = QtWidgets.QRadioButton("开")
        self.random_brightness_no = QtWidgets.QRadioButton("关")
        self.random_brightness_layout.addWidget(self.random_brightness_label)
        self.random_brightness_layout.addWidget(self.random_brightness_yes)
        self.random_brightness_layout.addWidget(self.random_brightness_no)
        self.random_brightness_layout.addStretch()
        self.advanced_settings_layout.addLayout(self.random_brightness_layout)

        # 随机对比度
        self.random_contrast_layout = QtWidgets.QHBoxLayout()
        self.random_contrast_label = QtWidgets.QLabel("随机对比度:")
        self.random_contrast_yes = QtWidgets.QRadioButton("开")
        self.random_contrast_no = QtWidgets.QRadioButton("关")
        self.random_contrast_layout.addWidget(self.random_contrast_label)
        self.random_contrast_layout.addWidget(self.random_contrast_yes)
        self.random_contrast_layout.addWidget(self.random_contrast_no)
        self.random_contrast_layout.addStretch()
        self.advanced_settings_layout.addLayout(self.random_contrast_layout)

        # 随机饱和度
        self.random_saturation_layout = QtWidgets.QHBoxLayout()
        self.random_saturation_label = QtWidgets.QLabel("随机饱和度:")
        self.random_saturation_yes = QtWidgets.QRadioButton("开")
        self.random_saturation_no = QtWidgets.QRadioButton("关")
        self.random_saturation_layout.addWidget(self.random_saturation_label)
        self.random_saturation_layout.addWidget(self.random_saturation_yes)
        self.random_saturation_layout.addWidget(self.random_saturation_no)
        self.random_saturation_layout.addStretch()
        self.advanced_settings_layout.addLayout(self.random_saturation_layout)

        # 镜像
        self.random_mirror_layout = QtWidgets.QHBoxLayout()
        self.random_mirror_label = QtWidgets.QLabel("镜像:")
        self.random_mirror_yes = QtWidgets.QRadioButton("开")
        self.random_mirror_no = QtWidgets.QRadioButton("关")
        self.random_mirror_layout.addWidget(self.random_mirror_label)
        self.random_mirror_layout.addWidget(self.random_mirror_yes)
        self.random_mirror_layout.addWidget(self.random_mirror_no)
        self.random_mirror_layout.addStretch()
        self.advanced_settings_layout.addLayout(self.random_mirror_layout)

        # 随机旋转
        self.random_rotation_layout = QtWidgets.QHBoxLayout()
        self.random_rotation_label = QtWidgets.QLabel("随机旋转:")
        self.random_rotation_yes = QtWidgets.QRadioButton("开")
        self.random_rotation_no = QtWidgets.QRadioButton("关")
        self.random_rotation_layout.addWidget(self.random_rotation_label)
        self.random_rotation_layout.addWidget(self.random_rotation_yes)
        self.random_rotation_layout.addWidget(self.random_rotation_no)
        self.random_rotation_layout.addStretch()
        self.advanced_settings_layout.addLayout(self.random_rotation_layout)

        self.layout_optimization.addLayout(self.advanced_settings_layout)

        self.groupBox_train_setting = QtWidgets.QGroupBox("训练设置")
        self.train_setting_layout = QtWidgets.QVBoxLayout(self.groupBox_train_setting)

        # 训练设备选择
        self.device_selection_layout = QtWidgets.QHBoxLayout()
        self.device_selection_label = QtWidgets.QLabel("训练设备:")
        self.cmbDeviceSelection = QtWidgets.QComboBox()
        self.cmbDeviceSelection.addItems(["本地CPU", "本地GPU", "云端CPU", "云端GPU"])
        self.device_selection_layout.addWidget(self.device_selection_label)
        self.device_selection_layout.addWidget(self.cmbDeviceSelection)
        self.device_selection_layout.addStretch()
        self.train_setting_layout.addLayout(self.device_selection_layout)

        self.train_button_layout = QtWidgets.QHBoxLayout()
        self.start_train_button = QtWidgets.QPushButton('Train', self)
        self.start_train_button.clicked.connect(self.on_train_button_clicked)
        self.on_stop_button = QtWidgets.QPushButton('Stop', self)
        self.on_stop_button.clicked.connect(self.on_stop_button_clicked)
        self.on_resume_button = QtWidgets.QPushButton('Resume', self)
        self.on_resume_button.clicked.connect(self.on_resume_button_clicked)
        self.train_setting_layout.addWidget(self.start_train_button)
        self.train_setting_layout.addWidget(self.on_stop_button)
        self.train_setting_layout.addWidget(self.on_resume_button)

        setting_layout.addWidget(self.groupBox_params)
        setting_layout.addWidget(self.groupBox_image_size)
        setting_layout.addWidget(self.groupBox_training)
        setting_layout.addWidget(self.groupBox_optimization)
        setting_layout.addWidget(self.groupBox_train_setting)
        setting_layout.addStretch()

        # 创建中间容器
        self.middle_container = QtWidgets.QWidget()
        self.middle_layout = QtWidgets.QVBoxLayout(self.middle_container)

        self.loss_fig = Figure(figsize=(4, 3), dpi=100)
        ax1 = self.loss_fig.add_subplot(111)
        x = np.linspace(0, 10, 100)
        y = np.sin(x)
        ax1.plot(x, y, color='y')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title("LOSS")
        self.loss_canvas = FigureCanvas(self.loss_fig)
        self.middle_layout.addWidget(self.loss_canvas)

        self.F1_fig = Figure(figsize=(4, 3), dpi=100)
        ax2 = self.F1_fig.add_subplot(111)
        y = np.cos(x)
        ax2.plot(x, y, color='b')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('F1')
        ax2.set_title('F1 Score')
        self.F1_canvas = FigureCanvas(self.F1_fig)
        self.middle_layout.addWidget(self.F1_canvas)

        # 创建右侧容器
        self.right_container = QtWidgets.QWidget()
        self.data_layout = QtWidgets.QVBoxLayout(self.right_container)

         # 训练状态
        self.groupBox_status = QtWidgets.QGroupBox("训练状态")
        self.layout_status = QtWidgets.QVBoxLayout(self.groupBox_status)

        # 当前训练次数
        self.epoch_display_layout = QtWidgets.QHBoxLayout()
        self.epoch_display_label = QtWidgets.QLabel("Epoch:")
        self.epoch_display_layout.addWidget(self.epoch_display_label)
        self.epoch_display_layout.addStretch()
        self.layout_status.addLayout(self.epoch_display_layout)

        # 当前迭代次数
        self.data_display_layout = QtWidgets.QHBoxLayout()
        self.data_display_label = QtWidgets.QLabel("迭代:")
        self.data_display_layout.addWidget(self.data_display_label)
        self.data_display_layout.addStretch()
        self.layout_status.addLayout(self.data_display_layout)

        # 学习速率
        self.learning_rate_display_layout = QtWidgets.QHBoxLayout()
        self.learning_rate_display_label = QtWidgets.QLabel("学习速率:")
        self.learning_rate_display_layout.addWidget(self.learning_rate_display_label)
        self.learning_rate_display_layout.addStretch()
        self.layout_status.addLayout(self.learning_rate_display_layout)

        # 损失
        self.loss_display_layout = QtWidgets.QHBoxLayout()
        self.loss_display_label = QtWidgets.QLabel("损失:")
        self.loss_display_layout.addWidget(self.loss_display_label)
        self.loss_display_layout.addStretch()
        self.layout_status.addLayout(self.loss_display_layout)

        # 已用时间显示
        self.time_display_layout = QtWidgets.QHBoxLayout()
        self.time_display_label = QtWidgets.QLabel("已用时间:")
        self.time_display_layout.addWidget(self.time_display_label)
        self.time_display_layout.addStretch()
        self.layout_status.addLayout(self.time_display_layout)

        # 将各个组添加到右侧容器的布局中
        self.data_layout.addWidget(self.groupBox_status)

        # 添加弹性空间
        self.data_layout.addStretch()
        
        self.splitter = QtWidgets.QSplitter(Qt.Horizontal)
        self.splitter.addWidget(self.left_container)
        self.splitter.addWidget(self.middle_container)
        self.splitter.addWidget(self.right_container)
        self.splitter.setSizes([250, 1000,250])

        self.main_layout = QtWidgets.QVBoxLayout(self)
        self.main_layout.addWidget(self.splitter)

    def on_aspect_ratio_changed(self, state):
        if state == Qt.Checked:
            self.input_height.setEnabled(False)
        else:
            self.input_height.setEnabled(True)

    def on_train_button_clicked(self):
        QtWidgets.QMessageBox.information(self, "Training Started", "Training process has been started.")

    def on_stop_button_clicked(self):
        QtWidgets.QMessageBox.information(self, "Stop Training", "Training process has been stopped.")

    def on_resume_button_clicked(self):
        QtWidgets.QMessageBox.information(self, "Training Started", "Training process has been resume.")

if __name__ == "__main__":
    import sys
    app = QtWidgets.QApplication(sys.argv)
    window = TrainWidget()
    window.show()
    sys.exit(app.exec_())