import sys
import os
from PyQt5 import QtCore, QtWidgets
from PyQt5.QtCore import Qt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import numpy as np

# 添加项目根目录到系统路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.insert(0, project_root)

# 现在可以导入其他模块
from widget.label_visualizer import LabelVisualizerWidget
from widget.dataset_import_widget import DatasetImportDialog
from widget.dataset_validator import DatasetValidator
from widget.model_info_widget import ModelInfoWidget

class ValidWidget(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.dataset_info = None  # 添加数据集信息属性
        self.setupUi()
        self.connectSignals()

    def setupUi(self):
        """设置UI界面"""
        self.setObjectName("ValidWidget")
        self.resize(1200, 800)

        # 主布局使用水平分割器
        self.main_splitter = QtWidgets.QSplitter(Qt.Horizontal)
        
        # 左侧控制面板
        self.left_panel = QtWidgets.QWidget()
        left_layout = QtWidgets.QVBoxLayout(self.left_panel)

        # 1. 数据集选择区域
        self.dataset_group = QtWidgets.QGroupBox("数据集选择")
        dataset_layout = QtWidgets.QVBoxLayout()
        
        # 数据集路径显示和选择
        path_layout = QtWidgets.QHBoxLayout()
        self.dataset_path_label = QtWidgets.QLabel("当前数据集：未选择")
        self.select_dataset_btn = QtWidgets.QPushButton("选择数据集")
        path_layout.addWidget(self.dataset_path_label)
        path_layout.addWidget(self.select_dataset_btn)
        dataset_layout.addLayout(path_layout)
        
        # 数据集统计信息
        self.dataset_info_label = QtWidgets.QLabel(
            "数据集信息：\n- 验证集：0张图片\n- 测试集：0张图片\n- 类别数：0"
        )
        dataset_layout.addWidget(self.dataset_info_label)
        
        # 添加数据集分割选择
        split_layout = QtWidgets.QHBoxLayout()
        self.split_label = QtWidgets.QLabel("数据集分割:")
        self.split_combo = QtWidgets.QComboBox()
        self.split_combo.addItems(["test", "val"])
        split_layout.addWidget(self.split_label)
        split_layout.addWidget(self.split_combo)
        dataset_layout.addLayout(split_layout)
        
        self.dataset_group.setLayout(dataset_layout)
        left_layout.addWidget(self.dataset_group)

        # 2. 模型选择区域
        self.model_group = QtWidgets.QGroupBox("模型选择")
        model_layout = QtWidgets.QVBoxLayout()
        
        # 模型类型选择
        type_layout = QtWidgets.QHBoxLayout()
        self.model_type_label = QtWidgets.QLabel("模型类型:")
        self.model_type_combo = QtWidgets.QComboBox()
        self.model_type_combo.addItems(["YOLOv8", "DeeplabV3Plus", "UNet"])
        type_layout.addWidget(self.model_type_label)
        type_layout.addWidget(self.model_type_combo)
        model_layout.addLayout(type_layout)
        
        # 模型权重选择
        weights_layout = QtWidgets.QHBoxLayout()
        self.weights_path_label = QtWidgets.QLabel("模型权重：未选择")
        self.select_weights_btn = QtWidgets.QPushButton("选择权重文件")
        weights_layout.addWidget(self.weights_path_label)
        weights_layout.addWidget(self.select_weights_btn)
        model_layout.addLayout(weights_layout)
        
        self.model_group.setLayout(model_layout)
        left_layout.addWidget(self.model_group)

        # 3. 验证参数设置
        self.params_group = QtWidgets.QGroupBox("验证参数")
        params_layout = QtWidgets.QVBoxLayout()
        
        # 置信度阈值
        conf_layout = QtWidgets.QHBoxLayout()
        self.conf_label = QtWidgets.QLabel("置信度阈值:")
        self.conf_slider = QtWidgets.QSlider(Qt.Horizontal)
        self.conf_slider.setRange(0, 100)
        self.conf_slider.setValue(50)
        self.conf_value_label = QtWidgets.QLabel("0.50")
        conf_layout.addWidget(self.conf_label)
        conf_layout.addWidget(self.conf_slider)
        conf_layout.addWidget(self.conf_value_label)
        params_layout.addLayout(conf_layout)
        
        # IoU阈值
        iou_layout = QtWidgets.QHBoxLayout()
        self.iou_label = QtWidgets.QLabel("IoU阈值:")
        self.iou_slider = QtWidgets.QSlider(Qt.Horizontal)
        self.iou_slider.setRange(0, 100)
        self.iou_slider.setValue(50)
        self.iou_value_label = QtWidgets.QLabel("0.50")
        iou_layout.addWidget(self.iou_label)
        iou_layout.addWidget(self.iou_slider)
        iou_layout.addWidget(self.iou_value_label)
        params_layout.addLayout(iou_layout)
        
        self.params_group.setLayout(params_layout)
        left_layout.addWidget(self.params_group)

        # 4. 验证控制区域
        self.control_group = QtWidgets.QGroupBox("验证控制")
        control_layout = QtWidgets.QVBoxLayout()
        
        # 进度条
        self.progress_bar = QtWidgets.QProgressBar()
        control_layout.addWidget(self.progress_bar)
        
        # 控制按钮
        buttons_layout = QtWidgets.QHBoxLayout()
        self.start_valid_btn = QtWidgets.QPushButton("开始验证")
        self.stop_valid_btn = QtWidgets.QPushButton("停止验证")
        self.stop_valid_btn.setEnabled(False)
        buttons_layout.addWidget(self.start_valid_btn)
        buttons_layout.addWidget(self.stop_valid_btn)
        control_layout.addLayout(buttons_layout)
        
        self.control_group.setLayout(control_layout)
        left_layout.addWidget(self.control_group)

        # 5. 验证结果显示
        self.model_info_widget = ModelInfoWidget("验证结果")
        left_layout.addWidget(self.model_info_widget)

        # 右侧显示面板
        self.right_panel = QtWidgets.QWidget()
        right_layout = QtWidgets.QVBoxLayout(self.right_panel)

        # 图片预览和结果显示区域
        self.preview_splitter = QtWidgets.QSplitter(Qt.Vertical)
        
        # 预览列表
        self.preview_list = QtWidgets.QListWidget()
        self.preview_splitter.addWidget(self.preview_list)
        
        # 对比显示区域
        self.compare_widget = QtWidgets.QWidget()
        compare_layout = QtWidgets.QHBoxLayout(self.compare_widget)
        
        # 原始标注显示
        self.ground_truth_group = QtWidgets.QGroupBox("原始标注")
        ground_truth_layout = QtWidgets.QVBoxLayout()
        self.ground_truth_widget = LabelVisualizerWidget()
        ground_truth_layout.addWidget(self.ground_truth_widget)
        self.ground_truth_group.setLayout(ground_truth_layout)
        
        # 预测结果显示
        self.prediction_group = QtWidgets.QGroupBox("预测结果")
        prediction_layout = QtWidgets.QVBoxLayout()
        self.prediction_widget = LabelVisualizerWidget()
        prediction_layout.addWidget(self.prediction_widget)
        self.prediction_group.setLayout(prediction_layout)
        
        compare_layout.addWidget(self.ground_truth_group)
        compare_layout.addWidget(self.prediction_group)
        
        self.preview_splitter.addWidget(self.compare_widget)
        right_layout.addWidget(self.preview_splitter)

        # 添加左右面板到主分割器
        self.main_splitter.addWidget(self.left_panel)
        self.main_splitter.addWidget(self.right_panel)
        self.main_splitter.setSizes([400, 800])

        # 主布局
        main_layout = QtWidgets.QVBoxLayout(self)
        main_layout.addWidget(self.main_splitter)
        self.setLayout(main_layout)

    def connectSignals(self):
        """连接信号和槽"""
        # 数据集选择
        self.select_dataset_btn.clicked.connect(self.select_dataset)
        
        # 模型权重选择
        self.select_weights_btn.clicked.connect(self.select_weights)
        
        # 验证参数变化
        self.conf_slider.valueChanged.connect(self.update_conf_label)
        self.iou_slider.valueChanged.connect(self.update_iou_label)
        
        # 验证控制
        self.start_valid_btn.clicked.connect(self.start_validation)
        self.stop_valid_btn.clicked.connect(self.stop_validation)
        
        # 预览列表选择
        self.preview_list.itemClicked.connect(self.on_preview_item_selected)
        
        # 添加分割选择变化的信号连接
        self.split_combo.currentTextChanged.connect(self.on_split_changed)

    def set_dataset(self, dataset_info):
        """设置数据集信息"""
        try:
            dataset_path = dataset_info['processed_path']
            
            # 使用DatasetValidator验证数据集
            valid, error_msg, validated_info = DatasetValidator.validate_yolo_dataset(dataset_path)
            
            if not valid:
                format_guide = DatasetValidator.get_format_guide('YOLO')
                error_message = (
                    f"验证失败: {error_msg}\n\n"
                    f"正确的YOLO数据集格式应为:\n{format_guide}"
                )
                
                QtWidgets.QMessageBox.warning(
                    self,
                    "数据集错误",
                    error_message
                )
                return
            
            # 更新数据集信息
            val_images_path = os.path.join(dataset_path, 'val', 'images')
            test_images_path = os.path.join(dataset_path, 'test', 'images')
            
            if not os.path.exists(val_images_path):
                val_images_path = os.path.join(dataset_path, 'images', 'val')
            if not os.path.exists(test_images_path):
                test_images_path = os.path.join(dataset_path, 'images', 'test')
            
            self.dataset_info = {
                'processed_path': dataset_path,
                'val_count': len([f for f in os.listdir(val_images_path)
                                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]) if os.path.exists(val_images_path) else 0,
                'test_count': len([f for f in os.listdir(test_images_path)
                                 if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]) if os.path.exists(test_images_path) else 0,
                'stats': {
                    'categories': validated_info['categories']
                }
            }
            
            self.update_dataset_info()
            self.load_preview_list()
            
        except Exception as e:
            QtWidgets.QMessageBox.critical(
                self,
                "错误",
                f"加载数据集时发生错误：{str(e)}"
            )

    def select_dataset(self):
        """选择数据集"""
        if self.dataset_info:
            reply = QtWidgets.QMessageBox.question(
                self,
                "提示",
                "已存在导入的数据集，是否重新选择？",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No
            )
            if reply == QtWidgets.QMessageBox.No:
                return

        try:
            dataset_path = QtWidgets.QFileDialog.getExistingDirectory(
                self,
                "选择数据集目录",
                "",
                QtWidgets.QFileDialog.ShowDirsOnly
            )
            
            if not dataset_path:
                return
            
            # 使用DatasetValidator验证数据集
            valid, error_msg, dataset_info = DatasetValidator.validate_yolo_dataset(dataset_path)
            
            if not valid:
                format_guide = DatasetValidator.get_format_guide('YOLO')
                error_message = (
                    f"验证失败: {error_msg}\n\n"
                    f"正确的YOLO数据集格式应为:\n{format_guide}"
                )
                
                QtWidgets.QMessageBox.warning(
                    self,
                    "数据集错误",
                    error_message
                )
                return
            
            # 更新数据集信息
            val_images_path = os.path.join(dataset_path, 'val', 'images')
            test_images_path = os.path.join(dataset_path, 'test', 'images')
            
            if not os.path.exists(val_images_path):
                val_images_path = os.path.join(dataset_path, 'images', 'val')
            if not os.path.exists(test_images_path):
                test_images_path = os.path.join(dataset_path, 'images', 'test')
            
            self.dataset_info = {
                'processed_path': dataset_path,
                'val_count': len([f for f in os.listdir(val_images_path)
                                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]) if os.path.exists(val_images_path) else 0,
                'test_count': len([f for f in os.listdir(test_images_path)
                                 if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]) if os.path.exists(test_images_path) else 0,
                'stats': {
                    'categories': dataset_info['categories']
                }
            }
            
            self.update_dataset_info()
            self.load_preview_list()
            
        except Exception as e:
            QtWidgets.QMessageBox.critical(
                self,
                "错误",
                f"加载数据集时发生错误：{str(e)}"
            )

    def select_weights(self):
        """选择模型权重文件"""
        file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "选择模型权重文件",
            "",
            "Weight Files (*.pt *.pth);;All Files (*.*)"
        )
        if file_path:
            self.weights_path_label.setText(f"模型权重：{file_path}")

    def update_conf_label(self, value):
        """更新置信度标签"""
        self.conf_value_label.setText(f"{value/100:.2f}")

    def update_iou_label(self, value):
        """更新IoU标签"""
        self.iou_value_label.setText(f"{value/100:.2f}")

    def update_dataset_info(self):
        """更新数据集信息显示"""
        if self.dataset_info:
            self.dataset_path_label.setText(f"当前数据集：{self.dataset_info['processed_path']}")
            self.dataset_info_label.setText(
                f"数据集信息：\n"
                f"- 验证集：{self.dataset_info['val_count']}张图片\n"
                f"- 测试集：{self.dataset_info['test_count']}张图片\n"
                f"- 类别数：{self.dataset_info['stats']['categories']}"
            )

    def load_preview_list(self):
        """加载预览列表"""
        self.preview_list.clear()
        if self.dataset_info:
            current_split = self.split_combo.currentText()
            split_dir = os.path.join(self.dataset_info['processed_path'], current_split, 'images')
            if not os.path.exists(split_dir):
                split_dir = os.path.join(self.dataset_info['processed_path'], 'images', current_split)
            
            split_dir = os.path.normpath(split_dir)
            
            if os.path.exists(split_dir):
                print(f"Loading images from: {split_dir}")
                for img_file in os.listdir(split_dir):
                    if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                        self.preview_list.addItem(img_file)

    def on_split_changed(self, split):
        """处理数据集分割选择变化"""
        self.load_preview_list()

    def on_preview_item_selected(self, item):
        """处理预览项选择"""
        if hasattr(self, 'dataset_info'):
            img_file = item.text()
            current_split = self.split_combo.currentText()
            
            # 构建图片路径
            split_dir = os.path.join(self.dataset_info['processed_path'], current_split, 'images')
            if not os.path.exists(split_dir):
                split_dir = os.path.join(self.dataset_info['processed_path'], 'images', current_split)
            
            img_path = os.path.normpath(os.path.join(split_dir, img_file))
            
            # 构建标签路径 - 将 images 替换为 labels并将图片扩展名改为.txt
            label_file = os.path.splitext(img_file)[0] + '.txt'
            labels_dir = os.path.join(self.dataset_info['processed_path'], current_split, 'labels')
            if not os.path.exists(labels_dir):
                labels_dir = os.path.join(self.dataset_info['processed_path'], 'labels', current_split)
            
            label_path = os.path.normpath(os.path.join(labels_dir, label_file))
            
            # 显示原始标注
            self.ground_truth_widget.set_image(img_path, label_path)
            
            # 如果有预测结果，显示预测结果
            if hasattr(self, 'prediction_results') and img_file in self.prediction_results:
                pred_label_path = self.prediction_results[img_file]
                self.prediction_widget.set_image(img_path, pred_label_path)
            else:
                # 如果没有预测结果，显示原图
                self.prediction_widget.set_image(img_path)

    def start_validation(self):
        """开始验证"""
        # 检查必要条件
        if not hasattr(self, 'dataset_info'):
            QtWidgets.QMessageBox.warning(self, "警告", "请先选择数据集")
            return
        if self.weights_path_label.text() == "模型权重：未选择":
            QtWidgets.QMessageBox.warning(self, "警告", "请先选择模型权重文件")
            return

        try:
            # 更新UI状态
            self.start_valid_btn.setEnabled(False)
            self.stop_valid_btn.setEnabled(True)
            self.progress_bar.setValue(0)

            # 获取当前设置
            model_type = self.model_type_combo.currentText()
            weights_path = self.weights_path_label.text().replace("模型权重：", "")
            conf_thresh = float(self.conf_value_label.text())
            iou_thresh = float(self.iou_value_label.text())
            current_split = self.split_combo.currentText()

            # 创建临时目录存储预测结果
            temp_pred_dir = os.path.join(self.dataset_info['processed_path'], 'temp_predictions')
            os.makedirs(temp_pred_dir, exist_ok=True)

            # 初始化预测结果字典
            self.prediction_results = {}

            # 获取图片列表
            split_dir = os.path.join(self.dataset_info['processed_path'], current_split, 'images')
            if not os.path.exists(split_dir):
                split_dir = os.path.join(self.dataset_info['processed_path'], 'images', current_split)
            
            image_files = [f for f in os.listdir(split_dir) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            total_images = len(image_files)

            # TODO: 根据模型类型初始化对应的模型
            if model_type == "YOLOv8":
                from ultralytics import YOLO
                model = YOLO(weights_path)
                
                # 更新模型信息
                model_stats = {
                    'params': model.model.stats['params'],
                    'gradients': model.model.stats['gradients'],
                    'flops': model.model.stats['flops']
                }
                self.model_info_widget.update_model_info(model_stats)
            else:
                raise NotImplementedError(f"暂不支持的模型类型: {model_type}")

            # 初始化性能统计
            total_stats = {
                'preprocess': 0,
                'inference': 0,
                'loss': 0,
                'postprocess': 0
            }
            
            # 处理每张图片
            for i, img_file in enumerate(image_files):
                img_path = os.path.normpath(os.path.join(split_dir, img_file))
                
                # 运行预测
                results = model(img_path, conf=conf_thresh, iou=iou_thresh)
                
                # 保存预测结果为YOLO格式
                pred_label_path = os.path.join(temp_pred_dir, 
                                             os.path.splitext(img_file)[0] + '_pred.txt')
                
                # 将预测结果转换为YOLO格式并保存
                with open(pred_label_path, 'w') as f:
                    for r in results[0].boxes.data:
                        cls, x, y, w, h, conf = r
                        f.write(f"{int(cls)} {x} {y} {w} {h}\n")
                
                # 记录预测结果路径
                self.prediction_results[img_file] = pred_label_path
                
                # 更新进度
                progress = int((i + 1) / total_images * 100)
                self.progress_bar.setValue(progress)

                # 计算并更新平均性能指标
                if total_images > 0:
                    avg_stats = {
                        key: value / total_images 
                        for key, value in total_stats.items()
                    }
                    self.model_info_widget.update_performance_info(avg_stats)

            # 更新评估指标（示例数据，实际应从模型评估结果获取）
            metrics = {
                'mAP50': 0.85,
                'mAP50-95': 0.65,
                'inference_time': avg_stats['inference']
            }
            self.model_info_widget.update_metrics(metrics)

            # 更新类别详细指标（示例数据，实际应从模型评估结果获取）
            class_metrics = [
                {
                    'name': 'all',
                    'images': 360,
                    'instances': 808,
                    'precision': 0.705,
                    'recall': 0.708,
                    'map50': 0.773,
                    'map50_95': 0.437
                },
                {
                    'name': 'crazing',
                    'images': 76,
                    'instances': 169,
                    'precision': 0.572,
                    'recall': 0.331,
                    'map50': 0.49,
                    'map50_95': 0.206
                },
                # ... 其他类别的数据 ...
            ]
            self.model_info_widget.update_class_metrics(class_metrics)

            # 更新UI状态
            self.start_valid_btn.setEnabled(True)
            self.stop_valid_btn.setEnabled(False)
            self.progress_bar.setValue(100)

            # 如果当前有选中的图片，更新显示
            current_item = self.preview_list.currentItem()
            if current_item:
                self.on_preview_item_selected(current_item)

        except Exception as e:
            QtWidgets.QMessageBox.critical(
                self,
                "错误",
                f"验证过程中发生错误：{str(e)}"
            )
            self.start_valid_btn.setEnabled(True)
            self.stop_valid_btn.setEnabled(False)

    def stop_validation(self):
        """停止验证"""
        # TODO: 实现停止验证逻辑
        self.start_valid_btn.setEnabled(True)
        self.stop_valid_btn.setEnabled(False)

if __name__ == "__main__":
    import sys
    from PyQt5.QtWidgets import QApplication
    
    # 添加项目根目录到系统路径
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    sys.path.insert(0, project_root)
    
    app = QApplication(sys.argv)
    window = ValidWidget()
    window.show()
    sys.exit(app.exec_())