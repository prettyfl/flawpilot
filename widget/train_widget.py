import sys
import os
from PyQt5 import QtCore, QtGui, QtWidgets
import PyQt5.QtWidgets
from PyQt5.QtCore import Qt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import numpy as np
from PyQt5.QtWidgets import QFileDialog, QMessageBox

# 获取项目根目录
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

from config.train_manager import TrainManager

class TrainWidget(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.train_manager = TrainManager()
        self.setupUi()
        self.connectSignals()
        
        # 使用 getattr 来安全地获取 total_images 属性，如果不存在则使用默认值
        self.total_images = getattr(self.train_manager, 'total_images', 1000)
        
        self.using_mock_data = self.total_images == 1000  # 假设1000是默认值
        if self.using_mock_data:
            QMessageBox.information(self, "使用模拟数据", "未找到实际数据集，将使用模拟数据进行训练。")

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
        self.cmbModelSelection.addItem("YOLOv8")
        self.cmbModelSelection.addItem("CustomYOLO")
        self.model_selection_layout.addWidget(self.model_label)
        self.model_selection_layout.addWidget(self.cmbModelSelection)
        self.import_model_button = QtWidgets.QPushButton("导入自定义模型")
        self.model_selection_layout.addWidget(self.import_model_button)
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
        self.warmup_start_label = QtWidgets.QLabel("Warm up 始:")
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

        # 随机比度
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

        # 失
        self.loss_display_layout = QtWidgets.QHBoxLayout()
        self.loss_display_label = QtWidgets.QLabel("损失:")
        self.loss_display_layout.addWidget(self.loss_display_label)
        self.loss_display_layout.addStretch()
        self.layout_status.addLayout(self.loss_display_layout)

        # 已用时显示
        self.time_display_layout = QtWidgets.QHBoxLayout()
        self.time_display_label = QtWidgets.QLabel("已用时间:")
        self.time_display_layout.addWidget(self.time_display_label)
        self.time_display_layout.addStretch()
        self.layout_status.addLayout(self.time_display_layout)

        # 将各个组添加到右容器的布局中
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

        # 修改批量大小和迭代次数的输入框
        self.batch_size_input.textChanged.connect(self.updateIterations)
        self.iterations_input.textChanged.connect(self.updateBatchSize)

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

    def connectSignals(self):
        # 连接UI控件到TrainManager的方法
        self.cmbModelSelection.currentIndexChanged.connect(self.updateModelConfig)
        self.cmbBackboneSelection.currentIndexChanged.connect(self.updateModelConfig)
        self.checkbox_aspect_ratio.stateChanged.connect(self.updateImageSettings)
        self.input_channel.textChanged.connect(self.updateImageSettings)
        self.input_width.textChanged.connect(self.updateImageSettings)
        self.input_height.textChanged.connect(self.updateImageSettings)
        self.batch_size_input.textChanged.connect(self.updateOptimizationSettings)
        self.epochs_input.textChanged.connect(self.updateOptimizationSettings)
        self.learning_rate_input.textChanged.connect(self.updateOptimizationSettings)
        self.cmbOptimizerSelection.currentIndexChanged.connect(self.updateOptimizationSettings)
        self.data_augmentation_checkbox.stateChanged.connect(self.updateAugmentationSettings)
        self.cmbDeviceSelection.currentIndexChanged.connect(self.updateTrainingSettings)
        self.start_train_button.clicked.connect(self.train_manager.start_training)
        self.on_stop_button.clicked.connect(self.train_manager.stop_training)
        self.on_resume_button.clicked.connect(self.train_manager.resume_training)

        # 连接TrainManager的信号到UI更新方法
        self.train_manager.model_changed.connect(self.updateModelUI)
        self.train_manager.image_settings_changed.connect(self.updateImageSettingsUI)
        self.train_manager.optimization_settings_changed.connect(self.updateOptimizationSettingsUI)
        self.train_manager.augmentation_settings_changed.connect(self.updateAugmentationSettingsUI)
        self.train_manager.training_status_updated.connect(self.updateTrainingStatusUI)

        # 添加这一行来连接导入自定义模型钮的点击事件
        self.import_model_button.clicked.connect(self.importCustomModel)
        self.cmbModelSelection.currentTextChanged.connect(self.onModelSelectionChanged)

    def updateModelConfig(self):
        model = self.cmbModelSelection.currentText()
        backbone = self.cmbBackboneSelection.currentText()
        self.train_manager.update_model_config(model, backbone)
        
        # 根据选择的模型显示或隐藏backbone选择
        if model in ['DeepLabV3Plus', 'Yolo11']:
            self.cmbBackboneSelection.setVisible(True)
            self.backbone_label.setVisible(True)
        else:
            self.cmbBackboneSelection.setVisible(False)
            self.backbone_label.setVisible(False)

    def updateImageSettings(self):
        width = int(self.input_width.text()) if self.input_width.text() else 0
        height = int(self.input_height.text()) if self.input_height.text() else 0
        channels = int(self.input_channel.text()) if self.input_channel.text() else 0
        aspect_ratio_locked = self.checkbox_aspect_ratio.isChecked()
        self.train_manager.update_image_settings(width, height, channels, aspect_ratio_locked)

    def updateOptimizationSettings(self):
        try:
            batch_size = self.batch_size_input.text()
            iterations = self.iterations_input.text()
            epochs = self.epochs_input.text()
            learning_rate = self.learning_rate_input.text()
            optimizer = self.cmbOptimizerSelection.currentText()
            lr_schedule = self.cmbLRScheduleSelection.currentText()
            
            self.train_manager.update_optimization_settings(
                batch_size, iterations, epochs, learning_rate, optimizer, lr_schedule
            )
        except Exception as e:
            QMessageBox.warning(self, "Error", f"Failed to update optimization settings: {str(e)}")

    def updateAugmentationSettings(self):
        flip = self.random_flip_yes.isChecked()
        brightness = self.random_brightness_yes.isChecked()
        contrast = self.random_contrast_yes.isChecked()
        saturation = self.random_saturation_yes.isChecked()
        mirror = self.random_mirror_yes.isChecked()
        rotation = self.random_rotation_yes.isChecked()
        self.train_manager.update_augmentation_settings(flip, brightness, contrast, saturation, mirror, rotation)

    def updateTrainingSettings(self):
        device = self.cmbDeviceSelection.currentText()
        self.train_manager.update_training_settings(device)

    def updateModelUI(self, model_name):
        # 更新UI以反映模型变化
        pass

    def updateImageSettingsUI(self, settings):
        # 更新UI以反映图像设置变化
        pass

    def updateOptimizationSettingsUI(self, settings):
        # 更新UI以反映优化设置变化
        pass

    def updateAugmentationSettingsUI(self, settings):
        # 更新UI以映数据增强设置变化
        pass

    def updateTrainingStatusUI(self, status):
        # 更新UI以反映训练状态
        self.epoch_display_label.setText(f"Epoch: {status['epoch']}")
        self.loss_display_label.setText(f"Loss: {status['loss']:.4f}")
        
        # 更新图表
        fig = self.train_manager.plot_training_progress()
        self.loss_canvas.figure = fig
        self.loss_canvas.draw()

    def importCustomModel(self):
        if not self.show_import_guide():
            return

        try:
            model_dir = QFileDialog.getExistingDirectory(self, "选择自定义 YOLO 模型目录")
            if model_dir:
                success, message = self.train_manager.import_custom_model(model_dir)
                if success:
                    self.train_manager.custom_model_dir = model_dir
                    self.cmbModelSelection.addItem("CustomYOLO")
                    self.cmbModelSelection.setCurrentText("CustomYOLO")
                    QMessageBox.information(self, "导入成功", message)
                else:
                    QMessageBox.warning(self, "导入失败", message)
            else:
                print("No directory selected.")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"导入模型时发生错误：{str(e)}")

    def show_custom_model_params(self):
        # 创建一个对话框来输入自定义模型参数
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("自定义模型参数")
        layout = QtWidgets.QVBoxLayout()

        # 添加参数输入框（这里以一个简单的例子为示范）
        param1_layout = QtWidgets.QHBoxLayout()
        param1_label = QtWidgets.QLabel("参数1:")
        param1_input = QtWidgets.QLineEdit()
        param1_layout.addWidget(param1_label)
        param1_layout.addWidget(param1_input)
        layout.addLayout(param1_layout)

        # 添加确定和取消按钮
        button_box = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        button_box.accepted.connect(dialog.accept)
        button_box.rejected.connect(dialog.reject)
        layout.addWidget(button_box)

        dialog.setLayout(layout)

        if dialog.exec_() == QtWidgets.QDialog.Accepted:
            # 获取参数值并更新到 TrainManager
            param1 = param1_input.text()
            self.train_manager.update_custom_model_params(param1=param1)

    def show_import_guide(self):
        guide_text = """
        导入自定义 YOLO 模型需要满足以下要求：

        1. 选择包含模型代码的根目录。
        2. 目录结构应与 YOLOv8 相同，特别是：
           - 必须包含 'models' 目录
           - 'models' 目录中必须有 'yolo.py' 文件
        3. 'yolo.py' 文件中必须定义一个继承自 YOLOv8 自定义 YOLO 类。
        4. 自定义 YOLO 类应保持与原始 YOLOv8 相同的接口。

        目录结构示例：
        selected_directory/
        ├── models/
        │   ├── yolo.py (包含自定义 YOLO 类)
        │   └── ... (其他相关文件)
        ├── utils/
        └── ... (其他 YOLOv8 相关目录和文件)

        是否继续导入模型？
        """
        reply = QMessageBox.question(self, '导入指南', guide_text, 
                                     QMessageBox.Yes | QMessageBox.No, 
                                     QMessageBox.No)
        return reply == QMessageBox.Yes

    def onModelSelectionChanged(self, model_name):
        if model_name == "CustomYOLO":
            self.import_model_button.setEnabled(True)
        else:
            self.import_model_button.setEnabled(False)
        self.train_manager.update_model_config(model_name, self.cmbBackboneSelection.currentText())

    def updateIterations(self):
        try:
            if self.batch_size_input.text():
                batch_size = int(self.batch_size_input.text())
                if batch_size <= 0:
                    raise ValueError("Batch size must be positive")
                iterations = max(1, self.total_images // batch_size)
                self.iterations_input.blockSignals(True)
                self.iterations_input.setText(str(iterations))
                self.iterations_input.blockSignals(False)
        except ValueError as e:
            QMessageBox.warning(self, "Invalid Input", str(e))
            self.batch_size_input.setText("")

    def updateBatchSize(self):
        try:
            if self.iterations_input.text():
                iterations = int(self.iterations_input.text())
                if iterations <= 0:
                    raise ValueError("Iterations must be positive")
                batch_size = max(1, self.total_images // iterations)
                self.batch_size_input.blockSignals(True)
                self.batch_size_input.setText(str(batch_size))
                self.batch_size_input.blockSignals(False)
        except ValueError as e:
            QMessageBox.warning(self, "Invalid Input", str(e))
            self.iterations_input.setText("")

if __name__ == "__main__":
    import sys
    app = QtWidgets.QApplication(sys.argv)
    window = TrainWidget()
    window.show()
    sys.exit(app.exec_())
