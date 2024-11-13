############################################
import sys
import os
from PyQt5 import QtCore, QtWidgets
from PyQt5.QtCore import Qt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import numpy as np
from PyQt5.QtWidgets import QFileDialog, QMessageBox, QDialog, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QCheckBox
import paramiko
import traceback

# 获取项目根目录
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

from config.train_s_manager import TrainManager
from data_aug_manager import DataAugManager
from training_manager import TrainingManager
from utils.ssh_credentials_manager import SSHCredentialsManager

class SSHLoginDialog(QDialog):
    
    def __init__(self, parent=None, credentials_manager=None):
        super().__init__(parent)
        self.credentials_manager = credentials_manager
        self.setWindowTitle("云端设备登录")
        self.setup_ui()
        self.load_saved_credentials()

    def setup_ui(self):
        layout = QVBoxLayout()

        # SSH命令输入
        ssh_cmd_layout = QHBoxLayout()
        ssh_cmd_label = QLabel("SSH命令:")
        self.ssh_cmd_input = QLineEdit()
        self.ssh_cmd_input.setPlaceholderText("root@ssh.instance.autodl.com")
        ssh_cmd_layout.addWidget(ssh_cmd_label)
        ssh_cmd_layout.addWidget(self.ssh_cmd_input)
        layout.addLayout(ssh_cmd_layout)

        # 密码输入
        password_layout = QHBoxLayout()
        password_label = QLabel("密码:")
        self.password_input = QLineEdit()
        self.password_input.setEchoMode(QLineEdit.Password)
        password_layout.addWidget(password_label)
        password_layout.addWidget(self.password_input)
        layout.addLayout(password_layout)

        # 保存凭证选项
        self.save_credentials_checkbox = QCheckBox("保存凭证")
        layout.addWidget(self.save_credentials_checkbox)

        # 按钮
        button_layout = QHBoxLayout()
        self.ok_button = QPushButton("确定")
        self.cancel_button = QPushButton("取消")
        self.ok_button.clicked.connect(self.accept)
        self.cancel_button.clicked.connect(self.reject)
        button_layout.addWidget(self.ok_button)
        button_layout.addWidget(self.cancel_button)
        layout.addLayout(button_layout)

        self.setLayout(layout)

    def load_saved_credentials(self):
        if self.credentials_manager:
            ssh_cmd, password = self.credentials_manager.load_credentials()
            if ssh_cmd and password:
                self.ssh_cmd_input.setText(ssh_cmd)
                self.password_input.setText(password)
                self.save_credentials_checkbox.setChecked(True)

    def get_credentials(self):
        ssh_cmd = self.ssh_cmd_input.text()
        password = self.password_input.text()
        
        if self.save_credentials_checkbox.isChecked() and self.credentials_manager:
            self.credentials_manager.save_credentials(ssh_cmd, password)
            
        return ssh_cmd, password
    
class TrainWidget(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.ssh_credentials_manager = SSHCredentialsManager()
        self.train_manager = TrainManager()
        
        # 修改这里的初始化顺序
        from training_manager import TrainingManager  # 确保正确导入
        self.training_manager = TrainingManager(self.train_manager)
        
        self.data_aug_manager = DataAugManager()
        
        # 添加验证计时器 - 移到这里，在setupUi之前
        self.validation_timer = QtCore.QTimer()
        self.validation_timer.setSingleShot(True)  # 设置为单次触发
        self.validation_timer.setInterval(500)    # 设置0.5秒的延迟
        
        # 存储待验证的控件
        self.pending_validation = None
        self.pending_validation_params = None
        
        # 然后再调用setupUi和其他初始化方法
        self.setupUi()
        self.connectSignals()
        
        # 使用 getattr 来安全地获取 total_images 属性
        self.total_images = getattr(self.train_manager, 'total_images', 1000)
        
        self.using_mock_data = self.total_images == 1000  # 假设1000是默认值
        # if self.using_mock_data:
        #     QMessageBox.information(self, "使用模拟数据", "未找到实际数据集，将使用模拟数据进行训练。")

        self.ssh_client = None

        # 添加用于存储训练指标的列表
        self.epochs = []
        self.train_loss_values = []
        self.val_loss_values = []
        self.map50_values = []      
        
        # 确保 training_manager 已经正确初始化后再连接信号
        if hasattr(self.training_manager, 'metrics_updated'):
            self.training_manager.metrics_updated.connect(self.update_plots)
        else:
            print("Warning: metrics_updated signal not found in training_manager")

        # 添加一个列表来跟踪需要在训练时锁定的控件
        self.lockable_widgets = []
        self.setup_lockable_widgets()

        # 添加输入验证器
        self.setup_input_validators()

        # 添加数据集导入对话框的引用
        self.dataset_import_dialog = None
        
        # 初始时禁用训练按钮
        self.start_train_button.setEnabled(False)
        self.on_stop_button.setEnabled(False)
        self.on_resume_button.setEnabled(False)

        # 添加数据集信息属性
        self.dataset_info = None

        # 初始化数据列表
        self.train_loss_values = []
        self.val_loss_values = []  # 新增验证loss列表
        self.f1_values = []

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
        
        # 创建一个字典来存储所有的数据增强选项
        self.aug_options = {
            'random_flip': ('随机水平翻转', QtWidgets.QCheckBox("开启")),
            'random_brightness': ('随机亮度', QtWidgets.QCheckBox("开启")),
            'random_contrast': ('随机对比度', QtWidgets.QCheckBox("开启")),
            'random_saturation': ('随机饱和度', QtWidgets.QCheckBox("开启")),
            'mirror': ('镜像', QtWidgets.QCheckBox("开启")),
            'random_rotation': ('随机旋转', QtWidgets.QCheckBox("开启"))
        }

        # 为每个选项创建布局并添加到advanced_settings_layout
        for option, (label, checkbox) in self.aug_options.items():
            option_layout = QtWidgets.QHBoxLayout()
            option_label = QtWidgets.QLabel(label)
            option_layout.addWidget(option_label)
            option_layout.addWidget(checkbox)
            option_layout.addStretch()
            self.advanced_settings_layout.addLayout(option_layout)

            # 设置默认状态为未选中
            checkbox.setChecked(False)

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

        # 在训练设置组中添加预训练权重选择
        self.pretrained_layout = QtWidgets.QHBoxLayout()
        self.pretrained_label = QtWidgets.QLabel("预训练权重:")
        self.pretrained_path = QtWidgets.QLineEdit()
        self.pretrained_path.setPlaceholderText("使用官方权重")
        self.pretrained_button = QtWidgets.QPushButton("浏览")
        self.pretrained_button.clicked.connect(self.select_pretrained_weights)
        
        self.pretrained_layout.addWidget(self.pretrained_label)
        self.pretrained_layout.addWidget(self.pretrained_path)
        self.pretrained_layout.addWidget(self.pretrained_button)
        self.train_setting_layout.addLayout(self.pretrained_layout)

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

        # 创建损失函数图表
        self.loss_fig = Figure(figsize=(4, 3), dpi=100)
        self.loss_ax = self.loss_fig.add_subplot(111)
        self.loss_ax.set_xlabel('Epoch')
        self.loss_ax.set_ylabel('Loss')
        self.loss_ax.set_title("Training and Validation Loss")
        self.loss_ax.grid(True)
        self.loss_canvas = FigureCanvas(self.loss_fig)
        self.middle_layout.addWidget(self.loss_canvas)

        # 创建mAP50图表（替换原来的F1分数图表）
        self.map_fig = Figure(figsize=(4, 3), dpi=100)
        self.map_ax = self.map_fig.add_subplot(111)
        self.map_ax.set_xlabel('Epoch')
        self.map_ax.set_ylabel('mAP50')
        self.map_ax.set_title('mAP50')
        self.map_ax.grid(True)
        self.map_canvas = FigureCanvas(self.map_fig)
        self.middle_layout.addWidget(self.map_canvas)

        # 创建右侧容器
        self.right_container = QtWidgets.QWidget()
        self.data_layout = QtWidgets.QVBoxLayout(self.right_container)

         # 训练状态
        self.groupBox_status = QtWidgets.QGroupBox("训练状态")
        self.layout_status = QtWidgets.QVBoxLayout(self.groupBox_status)

        # 创建状态显示标签
        self.status_labels = {}
        
        # Epoch 显示
        self.status_labels['epoch'] = self._create_status_label("Epoch:", "0/0")
        
        # 迭代次数显示
        self.status_labels['iteration'] = self._create_status_label("迭代:", "0/0")
        
        # 学习率显示
        self.status_labels['learning_rate'] = self._create_status_label("学习率:", "0.000000")

        # 回归损失显示
        self.status_labels['box_loss'] = self._create_status_label("box损失:", "0.0000")

        # 分类损失显示
        self.status_labels['cls_loss'] = self._create_status_label("cls损失:", "0.0000")
        
        # 回归损失显示
        self.status_labels['dfl_loss'] = self._create_status_label("dfl损失:", "0.0000")

        # 总损失显示
        self.status_labels['train_loss'] = self._create_status_label("总损失:", "0.0000")   
        
        # 已用时间显示
        self.status_labels['elapsed_time'] = self._create_status_label("已用时间:", "00:00:00")
        
        # 预估剩余时间显示
        self.status_labels['remaining_time'] = self._create_status_label("预计剩余:", "00:00:00")
        
        # 平均epoch耗时显示
        self.status_labels['avg_epoch_time'] = self._create_status_label("平均epoch耗时:", "00:00:00")

        # 将所有标签添加到状态布局中
        for label_info in self.status_labels.values():
            self.layout_status.addLayout(label_info['layout'])  # 使用 layout 键访问实际的布局对象

        # 添加弹性空间
        self.layout_status.addStretch()

        # 将状态组添加到右侧容器的布局中
        self.data_layout.addWidget(self.groupBox_status)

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

        # 修改优化设置区域的信号连接
        self.batch_size_input.editingFinished.connect(self.updateOptimizationSettings)
        self.epochs_input.editingFinished.connect(self.updateOptimizationSettings)
        self.iterations_input.editingFinished.connect(self.updateOptimizationSettings)
        self.learning_rate_input.editingFinished.connect(self.updateOptimizationSettings)

        # 添加信号连接
        self.training_manager.training_status_updated.connect(self.update_training_status)
        self.training_manager.training_time_updated.connect(self.update_training_time)
        self.training_manager.metrics_updated.connect(self.update_plots)

    def _create_status_label(self, title, initial_value=""):
        """创建状态显示的标签布局"""
        layout = QtWidgets.QHBoxLayout()
        title_label = QtWidgets.QLabel(title)
        value_label = QtWidgets.QLabel(initial_value)
        value_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        
        # 设置固定宽度以保持对齐
        title_label.setMinimumWidth(100)
        value_label.setMinimumWidth(100)
        
        layout.addWidget(title_label)
        layout.addWidget(value_label)
        layout.addStretch()
        
        # 返回包含所有必要信息的字典
        return {
            'layout': layout,        # 实��的布局对象
            'title': title_label,    # 标题标签
            'value': value_label     # 值标签
        }

    def on_aspect_ratio_changed(self, state):
        if state == Qt.Checked:
            self.input_height.setEnabled(False)
        else:
            self.input_height.setEnabled(True)

    def on_train_button_clicked(self):
        """处理训练按钮点击事件"""
        try:
            # 检查是否已导入数据集
            if not hasattr(self.train_manager, 'dataset_info') or not self.train_manager.dataset_info:
                print("训练管理器数据集状态:", getattr(self.train_manager, 'dataset_info', None))
                QtWidgets.QMessageBox.warning(
                    self,
                    "警告",
                    "请先导入数据集再开始训练。"
                )
                return
            
            print(f"开始训练，使用数据集: {self.train_manager.dataset_info}")
            
            # 收集训练参数
            training_params = self.collect_training_params()
            print(f"训练参数: {training_params}")
            
            # 更新训练管理器的参数
            self.training_manager.update_training_params(training_params)
            
            # 开始训练
            self.training_manager.start_training()
            
            # 更新UI状态
            self.lock_training_ui()
            QtWidgets.QMessageBox.information(
                self,
                "训练开始",
                "训练过程已启动，模型加载需要一定时间，请耐心等待。大约3-5分钟后，可在训练状态中查看训练进度。"
            )
            
        except Exception as e:
            print(f"启动训练时出错: {str(e)}")
            import traceback
            traceback.print_exc()
            QtWidgets.QMessageBox.critical(
                self,
                "错误",
                f"启动训练时发生错误：{str(e)}"
            )

    def collect_training_params(self):
        """收集训练参数"""
        try:
            params = {
                'model': self.cmbModelSelection.currentText(),
                'backbone': self.cmbBackboneSelection.currentText(),
                'batch_size': int(self.batch_size_input.text() or "32"),
                'epochs': int(self.epochs_input.text() or "100"),
                'learning_rate': float(self.learning_rate_input.text() or "0.001"),
                'optimizer': self.cmbOptimizerSelection.currentText(),
                'device': self.cmbDeviceSelection.currentText(),
                'image_size': {
                    'channels': int(self.input_channel.text()) if self.input_channel.text() else 3,
                    'width': int(self.input_width.text()) if self.input_width.text() else 416,
                    'height': int(self.input_height.text()) if self.input_height.text() else 416
                },
                'data_augmentation': {
                    'enabled': self.data_augmentation_checkbox.isChecked(),
                    'options': {
                        'random_flip': self.aug_options['random_flip'][1].isChecked(),
                        'random_brightness': self.aug_options['random_brightness'][1].isChecked(),
                        'random_contrast': self.aug_options['random_contrast'][1].isChecked(),
                        'random_saturation': self.aug_options['random_saturation'][1].isChecked(),
                        'mirror': self.aug_options['mirror'][1].isChecked(),
                        'random_rotation': self.aug_options['random_rotation'][1].isChecked()
                    }
                },
                'pretrained_weights': self.pretrained_path.text() or None,  # 添加预训练权重路径
            }
            print(f"收集到的训练参数: {params}")
            return params
        
        except Exception as e:
            print(f"收集训练参数时出错: {str(e)}")
            import traceback
            traceback.print_exc()
            raise

    def on_stop_button_clicked(self):
        QtWidgets.QMessageBox.information(self, "Stop Training", "Training process has been stopped.")

    def on_resume_button_clicked(self):
        try:
            # 尝试恢复训练
            self.training_manager.resume_training()
            
            # UI更新会通过信号处理函数完成
            # self.training_manager.training_resumed 信号会触发 self.onTrainingResumed
            
        except Exception as e:
            QtWidgets.QMessageBox.critical(
                self,
                "Resume Failed",
                f"Failed to resume training: {str(e)}"
            )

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
        self.data_augmentation_checkbox.stateChanged.connect(self.onDataAugmentationChanged)
        self.cmbDeviceSelection.currentIndexChanged.connect(self.updateTrainingSettings)
        self.start_train_button.clicked.connect(self.training_manager.start_training)
        self.on_stop_button.clicked.connect(self.training_manager.stop_training)
        self.on_resume_button.clicked.connect(self.training_manager.resume_training)

        # 连接TrainManager的信号到UI更新方法
        self.train_manager.model_changed.connect(self.updateModelUI)
        self.train_manager.image_settings_changed.connect(self.updateImageSettingsUI)
        self.train_manager.optimization_settings_changed.connect(self.updateOptimizationSettingsUI)
        self.train_manager.augmentation_settings_changed.connect(self.updateAugmentationSettingsUI)
        self.train_manager.training_status_updated.connect(self.update_training_status)

        # 添加这一行来连接导入自定义模型钮的点击事件
        self.import_model_button.clicked.connect(self.importCustomModel)
        self.cmbModelSelection.currentTextChanged.connect(self.onModelSelectionChanged)

        # 连接数据增强的信号
        self.data_augmentation_checkbox.stateChanged.connect(self.onDataAugmentationChanged)
        for option, (_, checkbox) in self.aug_options.items():
            checkbox.stateChanged.connect(lambda state, opt=option: self.onAugOptionChanged(opt, state))

        # 连接DataAugManager的信号
        self.data_aug_manager.augmentation_settings_changed.connect(self.updateAugmentationUI)

        # Connect training buttons to TrainingManager
        self.start_train_button.clicked.connect(self.training_manager.start_training)
        self.on_stop_button.clicked.connect(self.training_manager.stop_training)
        self.on_resume_button.clicked.connect(self.training_manager.resume_training)

        # Connect TrainingManager signals to UI update methods
        self.training_manager.training_started.connect(self.onTrainingStarted)
        self.training_manager.training_stopped.connect(self.onTrainingStopped)
        self.training_manager.training_resumed.connect(self.onTrainingResumed)
        self.training_manager.training_completed.connect(self.onTrainingCompleted)
        self.training_manager.training_progress_updated.connect(self.updateTrainingProgress)

        # Connect device selection to TrainingManager
        self.cmbDeviceSelection.currentTextChanged.connect(self.training_manager.set_device)
        
        # Connect the new signal
        self.training_manager.device_not_available.connect(self.showDeviceNotAvailableMessage)

        self.cmbDeviceSelection.currentTextChanged.connect(self.on_device_selection_changed)

        # 连接训练状态更新信号
        self.training_manager.training_progress_updated.connect(self.update_training_status)

        # 添加数据集导入信号的连接
        if hasattr(self, 'dataset_import_dialog') and self.dataset_import_dialog:
            self.dataset_import_dialog.dataset_imported.connect(self.on_dataset_imported)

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
        """更新图像设置"""
        try:
            # 获取输入值
            channels = int(self.input_channel.text()) if self.input_channel.text() else 0
            width = int(self.input_width.text()) if self.input_width.text() else 0
            height = int(self.input_height.text()) if self.input_height.text() else 0
            
            # 验证所有必填字段
            if not all([channels, width, height]):
                return
                
            aspect_ratio_locked = self.checkbox_aspect_ratio.isChecked()
            
            # 更新设置
            self.train_manager.update_image_settings(width, height, channels, aspect_ratio_locked)
            
        except ValueError:
            # 这里不需要额外处理，因为validate_input已经处理了输入验证
            pass
##############################################################
    def updateOptimizationSettings(self):
        """更新优化设置"""
        try:
            # 获取当前输入值
            batch_size = self.batch_size_input.text().strip()
            epochs = self.epochs_input.text().strip()
            iterations = self.iterations_input.text().strip()
            learning_rate = self.learning_rate_input.text().strip()
            optimizer = self.optimizer_combo.currentText()
            lr_schedule = self.lr_schedule_combo.currentText()

            # 创建设置字典
            settings = {
                'batch_size': batch_size if batch_size else '1',
                'epochs': epochs if epochs else '1',
                'iterations': iterations if iterations else '0',
                'learning_rate': learning_rate if learning_rate else '0.001',
                'optimizer': optimizer,
                'lr_schedule': lr_schedule
            }

            # 更新设置
            self.train_manager.update_optimization_settings(settings)
            
        except Exception as e:
            print(f"Error updating optimization settings: {str(e)}")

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

    # def updateTrainingStatusUI(self, status):
    #     # 更新UI以反映训练状态
    #     self.epoch_display_label.setText(f"Epoch: {status['epoch']}")
    #     self.loss_display_label.setText(f"Loss: {status['loss']:.4f}")
        
    #     # 更新图表
    #     fig = self.train_manager.plot_training_progress()
    #     self.loss_canvas.figure = fig
    #     self.loss_canvas.draw()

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
        # 创建一个对话框来输入定义模型参数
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

    def onDataAugmentationChanged(self, state):
        enabled = state == QtCore.Qt.Checked
        self.data_aug_manager.update_settings('enabled', enabled)
        for _, checkbox in self.aug_options.values():
            checkbox.setEnabled(enabled)

    def onAugOptionChanged(self, option, state):
        self.data_aug_manager.update_settings(option, state == QtCore.Qt.Checked)

    def updateAugmentationUI(self, settings):
        self.data_augmentation_checkbox.setChecked(settings['enabled'])
        for option, (_, checkbox) in self.aug_options.items():
            checkbox.setChecked(settings[option])

    def onTrainingStarted(self):
        """训练开始时的处理"""
        self.lock_training_ui()
        QtWidgets.QMessageBox.information(self, "Training Started", "Training process has been started.")

    def onTrainingStopped(self):
        """训练停止时的处理"""
        self.unlock_training_ui()
        QtWidgets.QMessageBox.information(self, "Training Stopped", "Training process has been stopped.")

    def onTrainingCompleted(self):
        """训练完成时的处理"""
        self.unlock_training_ui()
        QtWidgets.QMessageBox.information(self, "Training Completed", "Training process has been completed.")

    def onTrainingResumed(self):
        """训练恢复时的处理"""
        self.lock_training_ui()
        self.on_resume_button.setEnabled(False)
        QtWidgets.QMessageBox.information(self, "Training Resumed", "Training process has been resumed.")

    def updateTrainingProgress(self, progress_info):
        # Update UI elements with training progress information
        self.epoch_display_label.setText(f"Epoch: {progress_info['epoch']}")
        self.loss_display_label.setText(f"Loss: {progress_info['loss']:.4f}")
        
        # Update charts
        self.updateLossChart(progress_info['loss'])
        self.updateAccuracyChart(progress_info['accuracy'])

    def updateLossChart(self, loss):
        # Update loss chart
        pass

    def updateAccuracyChart(self, accuracy):
        # Update accuracy chart
        pass

    def showDeviceNotAvailableMessage(self, message):
        QtWidgets.QMessageBox.warning(self, "设备不可用", message)
        # 可选：将设备选择重置为CPU
        self.cmbDeviceSelection.setCurrentText("本地CPU")

    def on_device_selection_changed(self, device):
        dialog = SSHLoginDialog(self, self.ssh_credentials_manager)
        if device in ["云端CPU", "云端GPU"]:
            self.setup_cloud_connection()
        else:
            if self.ssh_client and self.ssh_client.get_transport():
                self.ssh_client.close()
                self.ssh_client = None

    def setup_cloud_connection(self):
        dialog = SSHLoginDialog(self)
        if dialog.exec_() == QDialog.Accepted:
            ssh_cmd, password = dialog.get_credentials()
            try:
                # 解析SSH命令
                username, hostname = ssh_cmd.split('@')
                
                # 创建SSH客户端
                self.ssh_client = paramiko.SSHClient()
                self.ssh_client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
                
                # 尝试连接
                self.ssh_client.connect(
                    hostname=hostname,
                    username=username,
                    password=password,
                    timeout=10
                )
                
                QMessageBox.information(self, "连接成功", "已成功连接到云端设备")
                
            except Exception as e:
                error_msg = str(e)
                suggestions = [
                    "请检查云端实例是否已开机",
                    "请确认SSH命令格式是否正确",
                    "请确认密码是否正确",
                    "请确认网络连接是否正常"
                ]
                
                detailed_msg = f"连接失败: {error_msg}\n\n可能的原因:\n" + "\n".join(f"- {s}" for s in suggestions)
                
                QMessageBox.warning(self, "连接失败", detailed_msg)
                # 重置设备选择为本地CPU
                self.cmbDeviceSelection.setCurrentText("本地CPU")

    def update_training_status(self, status):
        """更新训练状态显示"""
        try:
            print(f"Received status update: {status}")
            
            # 更新所有状态标签
            for key, value in status.items():
                if key in self.status_labels:
                    self.status_labels[key]['value'].setText(str(value))
                    print(f"Updated {key} to {value}")
                    
            # 更新图表
            if 'loss' in status:
                loss = float(status['loss'].replace(',', ''))
                self.update_plots({
                    'epoch': int(status['epoch'].split('/')[0]),
                    'loss': loss,
                    'map50': 0.0  # 暂时使用0.0，等待实际mAP50计算
                })
                
        except Exception as e:
            print(f"Error updating status: {str(e)}")
            import traceback
            traceback.print_exc()

    def update_training_time(self, time_info):
        """更新训练时间显示"""
        if not self.status_labels:
            return
        
        # 更新时间相关的标签
        self.status_labels['elapsed_time']['value'].setText(time_info['elapsed'])
        self.status_labels['remaining_time']['value'].setText(time_info['remaining'])
        self.status_labels['avg_epoch_time']['value'].setText(time_info['avg_epoch'])

    def update_plots(self, metrics):
        """更新训练指标图表"""
        try:
            # 更新数据列表
            self.epochs.append(metrics['epoch'])
            self.train_loss_values.append(metrics.get('train_loss', 0.0))
            self.val_loss_values.append(metrics.get('val_loss', 0.0))
            
            # 从box_loss、cls_loss和dfl_loss计算总mAP50
            # YOLOv8的mAP50通常在验证阶段计算
            # 这里我们可以用一个临时的计算方法或者使用0作为占位符
            current_map50 = metrics.get('map50', 0.0)  # 如果没有map50，默认为0
            self.map50_values.append(current_map50)

            # 清除旧图
            self.loss_ax.clear()
            self.map_ax.clear()

            # 重新绘制损失函数图（训练集和验证集）
            self.loss_ax.plot(self.epochs, self.train_loss_values, 'b-', label='Train Loss', linewidth=1.5)
            self.loss_ax.plot(self.epochs, self.val_loss_values, 'r--', label='Val Loss', linewidth=1.5)
            self.loss_ax.set_xlabel('Epoch')
            self.loss_ax.set_ylabel('Loss')
            self.loss_ax.set_title('Training and Validation Loss')
            self.loss_ax.grid(True, linestyle='--', alpha=0.7)
            self.loss_ax.legend(loc='upper right')

            # 设置y轴范围（loss图）
            if len(self.train_loss_values) > 1:
                # 获取所有非零loss值
                all_losses = [x for x in self.train_loss_values if x != 0]
                all_losses.extend([x for x in self.val_loss_values if x != 0])
                
                if all_losses:  # 如果存在非零loss值
                    min_loss = min(all_losses)
                    max_loss = max(all_losses)
                    
                    # 设置合理的y轴范围
                    y_min = min_loss * 0.9 if min_loss > 0 else 0
                    y_max = max_loss * 1.1
                    self.loss_ax.set_ylim([y_min, y_max])
                else:
                    self.loss_ax.set_ylim([0, 1])

            # 重新绘制mAP50图
            self.map_ax.plot(self.epochs, self.map50_values, 'g-', label='mAP50', linewidth=1.5)
            self.map_ax.set_xlabel('Epoch')
            self.map_ax.set_ylabel('mAP50')
            self.map_ax.set_title('mAP50')
            self.map_ax.grid(True, linestyle='--', alpha=0.7)
            self.map_ax.legend(loc='lower right')
            
            # 设置mAP50图的y轴范围（0-1）
            self.map_ax.set_ylim([0, 1])

            # 刷新画布
            self.loss_canvas.draw()
            self.map_canvas.draw()

        except Exception as e:
            print(f"Error updating plots: {str(e)}")
            import traceback
            traceback.print_exc()

    def setup_lockable_widgets(self):
        """设置需要在训练时锁定的控件列表"""
        # 模型配置区域
        self.lockable_widgets.extend([
            self.cmbModelSelection,
            self.cmbBackboneSelection,
            self.import_model_button,
            self.fpn_yes,
            self.fpn_no
        ])
        
        # 图像设置区域
        self.lockable_widgets.extend([
            self.input_channel,
            self.input_width,
            self.input_height,
            self.checkbox_aspect_ratio
        ])
        
        # 优化设置区域
        self.lockable_widgets.extend([
            self.batch_size_input,
            self.epochs_input,
            self.iterations_input,
            self.cmbOptimizerSelection,
            self.learning_rate_input,
            self.cmbLRScheduleSelection,
            self.step_decay_step_input,
            self.step_decay_rate_input,
            self.save_interval_input,
            self.warmup_start_input,
            self.warmup_steps_input
        ])
        
        # 数据增强区域
        self.lockable_widgets.append(self.data_augmentation_checkbox)
        for _, (_, checkbox) in self.aug_options.items():
            self.lockable_widgets.append(checkbox)
            
        # 训练设置区域 - 只添加设备选择，不包括训练控制按钮
        self.lockable_widgets.append(self.cmbDeviceSelection)
        self.lockable_widgets.append(self.pretrained_path)

    def lock_training_ui(self):
        """在训练开始时锁定UI元素"""
        for widget in self.lockable_widgets:
            widget.setEnabled(False)
            
        # 设置训练控制按钮的状态
        self.start_train_button.setEnabled(False)
        self.on_stop_button.setEnabled(True)
        self.on_resume_button.setEnabled(False)

    def unlock_training_ui(self):
        """在训练结束时解锁UI元素"""
        for widget in self.lockable_widgets:
            widget.setEnabled(True)
            
        # 设置训练控制按钮的状态
        self.start_train_button.setEnabled(True)
        self.on_stop_button.setEnabled(False)
        self.on_resume_button.setEnabled(True)

    def setup_input_validators(self):
        """设置输入验证器 - 现在主要用于设置样式和其他验证"""
        # 设置输入框的样式
        style = """
            QLineEdit {
                padding: 5px;
                border: 1px solid #ccc;
                border-radius: 3px;
            }
            QLineEdit:focus {
                border-color: #0078d4;
            }
        """
        
        # 应用样式
        self.batch_size_input.setStyleSheet(style)
        self.epochs_input.setStyleSheet(style)
        self.iterations_input.setStyleSheet(style)
        self.learning_rate_input.setStyleSheet(style)

    def set_dataset(self, dataset_info):
        """设置数据集信息"""
        try:
            print("\n开始设置数据集信息...")
            self.dataset_info = dataset_info
            
            # 直接设置 train_manager 的数据集信息
            if hasattr(self.train_manager, 'set_dataset_info'):
                self.train_manager.set_dataset_info(dataset_info)
            else:
                self.train_manager.dataset_info = dataset_info
            print(f"Train Manager 数据集状态: {getattr(self.train_manager, 'dataset_info', None)}")
            
            # 更新训练管理器
            if hasattr(self.training_manager, 'set_dataset_info'):
                self.training_manager.set_dataset_info(dataset_info)
            print(f"Training Manager 数据集状态: {getattr(self.training_manager, 'dataset_info', None)}")
            
            # 更新界面显示
            if hasattr(self, 'dataset_path_label'):
                self.dataset_path_label.setText(f"数据集路径: {dataset_info['processed_path']}")
            
            # 更新数据集统计信息
            if hasattr(self, 'dataset_stats_label'):
                stats = (
                    f"训练集: {dataset_info['train_count']} 张图片\n"
                    f"验证集: {dataset_info['val_count']} 张图片\n"
                    f"测试集: {dataset_info['test_count']} 张图片\n"
                    f"类别数: {dataset_info.get('stats', {}).get('categories', 'N/A')}"
                )
                self.dataset_stats_label.setText(stats)
            
            # 更新总图片数量
            self.total_images = (dataset_info['train_count'] + 
                               dataset_info['val_count'] + 
                               dataset_info['test_count'])
            
            # 启用训练按钮
            self.start_train_button.setEnabled(True)
            self.on_stop_button.setEnabled(False)
            self.on_resume_button.setEnabled(False)
            
            print("数据集信息已更新，训练按钮已启用")
            
        except Exception as e:
            print(f"设置数据集信息时出错: {str(e)}")
            import traceback
            traceback.print_exc()

    def on_dataset_imported(self, dataset_info):
        """处理数据集导入完成的回调"""
        try:
            print("正在处理导入的数据集...")
            print(f"接收到的数据集信息: {dataset_info}")  # 添加日志
            
            if not dataset_info:
                raise ValueError("数据集信息为空")
                
            # 确保数据集信息包含必要的字段
            required_fields = ['processed_path', 'train_count', 'val_count', 'test_count']
            missing_fields = [field for field in required_fields if field not in dataset_info]
            if missing_fields:
                raise ValueError(f"数据集信息缺少必要字段: {missing_fields}")
            
            # 更新训练管理器的数据集信息
            if hasattr(self, 'train_manager'):  # 确保 train_manager 存在
                self.train_manager.dataset_info = dataset_info  # 直接设置属性
                print(f"已更新 train_manager 的数据集信息: {self.train_manager.dataset_info}")
            
            # 更新训练参数
            if hasattr(self, 'training_manager'):  # 确保 training_manager 存在
                self.training_manager.update_dataset_info(dataset_info)
                print("已更新 training_manager 的数据集信息")
            
            # 更新界面显示和启用训练按钮
            self.set_dataset(dataset_info)
            
            # 更新总图片数量
            self.total_images = dataset_info['train_count'] + dataset_info['val_count'] + dataset_info['test_count']
            print(f"更新总图片数量: {self.total_images}")
            
            # 启用训练按钮
            if hasattr(self, 'start_train_button'):  # 确保按钮存在
                self.start_train_button.setEnabled(True)
                print("已启用训练按钮")
            
            print("数据集处理完成，可以开始训练")
            print(f"总图片数量: {self.total_images}")
            
        except Exception as e:
            print(f"处理数据集时出错: {str(e)}")
            import traceback
            traceback.print_exc()
            QtWidgets.QMessageBox.critical(
                self,
                "错误",
                f"设置数据集时发生错误：{str(e)}\n请检查数据集格式是否正确。"
            )

    def select_pretrained_weights(self):
        """选择预训练权重文件"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择预训练权重文件",
            "",
            "Weight Files (*.pt *.pth);;All Files (*.*)"
        )
        if file_path:
            self.pretrained_path.setText(file_path)

if __name__ == "__main__":
    import sys
    app = QtWidgets.QApplication(sys.argv)
    window = TrainWidget()
    window.show()
    sys.exit(app.exec_())

