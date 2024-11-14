#############################
from PyQt5 import QtCore, QtWidgets
from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel, 
                           QPushButton, QComboBox, QFileDialog, QProgressBar, 
                           QTableWidget, QTableWidgetItem, QMessageBox, 
                           QGroupBox, QSpinBox, QListWidget, QCheckBox, QWidget)
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QPixmap, QPainter, QPen, QColor, QImage
import os
import json
import xml.etree.ElementTree as ET
import re
import cv2
import numpy as np
import glob
import shutil
import random

class DatasetPreviewWidget(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(400, 400)
        self.setAlignment(Qt.AlignCenter)
        self.setText("选择图片以预览")
        self.boxes = []  # 存储标注框信息 [x, y, w, h]
        self.current_image = None
        self.original_size = None

    def set_image(self, image_path, label_path=None):
        try:
            print(f"\n正在加载图片: {image_path}")
            # 读取图片
            image = cv2.imread(image_path)
            if image is None:
                raise Exception(f"无法读取图片: {image_path}")
                
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            self.original_size = image.shape[:2]  # (height, width)
            height, width = self.original_size
            print(f"图片尺寸: {width}x{height}")
            
            # 清除之前的标注框
            self.boxes = []
            
            # 读取标注文件
            if label_path and os.path.exists(label_path):
                print(f"正在读取标注文件: {label_path}")
                with open(label_path, 'r') as f:
                    for line in f:
                        try:
                            values = line.strip().split()
                            if len(values) >= 5:
                                # YOLO格式：class_id, x_center, y_center, width, height (相对值 0-1)
                                class_id = int(values[0])
                                x_center_rel = float(values[1])  # 相对中心点x
                                y_center_rel = float(values[2])  # 相对中心点y
                                w_rel = float(values[3])         # 相对宽度
                                h_rel = float(values[4])         # 相对高度
                                
                                # 转换为像素坐标
                                x_center = int(x_center_rel * width)
                                y_center = int(y_center_rel * height)
                                w = int(w_rel * width)
                                h = int(h_rel * height)
                                
                                # 计算左上角坐标
                                x = max(0, x_center - w//2)
                                y = max(0, y_center - h//2)
                                
                                self.boxes.append((x, y, w, h))
                                print(f"添加标注框: class={class_id}, "
                                      f"相对坐标=({x_center_rel:.3f}, {y_center_rel:.3f}, {w_rel:.3f}, {h_rel:.3f}), "
                                      f"像素坐标=({x}, {y}, {w}, {h})")
                        except Exception as e:
                            print(f"警告：处理标注行时出错: {str(e)}, 行内容: {line}")
                            continue
            
            # 转换图片为QPixmap并显示
            bytes_per_line = 3 * width
            q_image = QImage(image.data, width, height, bytes_per_line, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(q_image)
            
            # 计算缩放尺寸，保持宽高比
            display_size = self.size()
            scaled_pixmap = pixmap.scaled(
                display_size,
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
            
            self.setPixmap(scaled_pixmap)
            self.current_image = scaled_pixmap
            print(f"图片加载完成，标注框数量: {len(self.boxes)}")
            print(f"原始尺寸: {width}x{height}")
            print(f"显示尺寸: {scaled_pixmap.width()}x{scaled_pixmap.height()}")
            
            # 强制重绘
            self.update()
            
        except Exception as e:
            error_msg = f"预览失败: {str(e)}"
            print(error_msg)
            import traceback
            traceback.print_exc()
            self.setText(error_msg)
            self.current_image = None
            self.boxes = []

    def paintEvent(self, event):
        super().paintEvent(event)
        
        if not (self.current_image and self.boxes and self.original_size):
            return
            
        try:
            painter = QPainter(self)
            
            # 设置画笔
            pen = QPen(QColor(255, 0, 0))  # 红色
            pen.setWidth(2)
            painter.setPen(pen)
            
            # 获取原始和缩放后的尺寸
            orig_h, orig_w = self.original_size
            scaled_w = self.current_image.width()
            scaled_h = self.current_image.height()
            
            # 计算缩放比例
            scale = min(scaled_w / orig_w, scaled_h / orig_h)
            
            # 计算图片在Label中的偏移量（居中显示）
            x_offset = (self.width() - scaled_w) // 2
            y_offset = (self.height() - scaled_h) // 2
            
            print(f"\n绘制信息:")
            print(f"缩放比例: {scale:.3f}")
            print(f"偏移量: ({x_offset}, {y_offset})")
            
            # 绘制所有标注框
            for i, (x_center, y_center, w, h) in enumerate(self.boxes):
                # 计算左上角坐标
                x = x_center - w//2
                y = y_center - h//2
                
                # 计算缩放后的坐标和尺寸
                box_x = int(x * scale) + x_offset
                box_y = int(y * scale) + y_offset
                box_w = int(w * scale)
                box_h = int(h * scale)
                
                print(f"标注框 {i+1}: 中点=({x_center}, {y_center}), "
                      f"左上角=({x}, {y}), 尺寸=({w}, {h}), "
                      f"缩放后=({box_x}, {box_y}, {box_w}, {box_h})")
                
                painter.drawRect(box_x, box_y, box_w, box_h)
            
        except Exception as e:
            print(f"绘制标注框时出错: {str(e)}")
            import traceback
            traceback.print_exc()

class DatasetImportDialog(QDialog):
    # 定义信号
    dataset_imported = pyqtSignal(dict)  # 发送导入的数据集信息

    def __init__(self, parent=None):
        super().__init__(parent)
        self.dataset_info = {}
        self.setupUI()
        
    def setupUI(self):
        self.setWindowTitle("导入数据集")
        self.resize(1200, 800)  # 增加窗口大小以适应预览区域
        
        # 主布局改为水平布局
        main_layout = QHBoxLayout()
        
        # 左侧布局（原有的控件）
        self.left_container = QtWidgets.QWidget()
        left_layout = QtWidgets.QVBoxLayout(self.left_container)
        
        # 数据集选择区域
        selection_group = QGroupBox("数据集选择")
        selection_layout = QVBoxLayout()
        
        # 格式选择
        format_layout = QHBoxLayout()
        self.format_label = QLabel("数据集格式:")
        self.format_combo = QComboBox()
        self.format_combo.addItems(["COCO", "VOC", "YOLO"])
        self.format_combo.currentTextChanged.connect(self.on_format_changed)
        format_layout.addWidget(self.format_label)
        format_layout.addWidget(self.format_combo)
        format_layout.addStretch()
        selection_layout.addLayout(format_layout)
        
        # 路径选择
        path_layout = QHBoxLayout()
        self.path_label = QLabel("数据集路径:")
        self.path_edit = QLabel("未选择")
        self.browse_btn = QPushButton("浏览")
        self.browse_btn.clicked.connect(self.browse_dataset)
        path_layout.addWidget(self.path_label)
        path_layout.addWidget(self.path_edit, 1)
        path_layout.addWidget(self.browse_btn)
        selection_layout.addLayout(path_layout)
        
        selection_group.setLayout(selection_layout)
        left_layout.addWidget(selection_group)
        
        # 数据集信息区域
        info_group = QGroupBox("数据集信息")
        info_layout = QVBoxLayout()
        
        # 基本信息表格
        self.info_table = QTableWidget(4, 2)
        self.info_table.setHorizontalHeaderLabels(["项目", "数值"])
        self.info_table.setItem(0, 0, QTableWidgetItem("图像总数"))
        self.info_table.setItem(1, 0, QTableWidgetItem("类别数量"))
        self.info_table.setItem(2, 0, QTableWidgetItem("标注总数"))
        self.info_table.setItem(3, 0, QTableWidgetItem("数据集大小"))
        self.info_table.horizontalHeader().setStretchLastSection(True)
        info_layout.addWidget(self.info_table)
        
        info_group.setLayout(info_layout)
        left_layout.addWidget(info_group)
        
        # 数据集分割设置
        split_group = QGroupBox("数据集分割")
        split_layout = QVBoxLayout()  # 改为垂直布局
        
        # 添加是否需要分割的选项
        split_option_layout = QHBoxLayout()
        self.split_checkbox = QCheckBox("重新划分数据集")
        self.split_checkbox.setChecked(False)  # 默认不重新划分
        self.split_checkbox.stateChanged.connect(self.on_split_checkbox_changed)
        split_option_layout.addWidget(self.split_checkbox)
        split_option_layout.addStretch()
        split_layout.addLayout(split_option_layout)
        
        # 分割比例设置（放在新的水平布局中）
        self.split_ratio_widget = QWidget()
        ratio_layout = QHBoxLayout()
        
        # 训练集比例
        train_layout = QHBoxLayout()
        train_label = QLabel("训练集:")
        self.train_spin = QSpinBox()
        self.train_spin.setRange(0, 100)
        self.train_spin.setValue(70)
        self.train_spin.setSuffix("%")
        train_layout.addWidget(train_label)
        train_layout.addWidget(self.train_spin)
        
        # 验证集比例
        val_layout = QHBoxLayout()
        val_label = QLabel("验证集:")
        self.val_spin = QSpinBox()
        self.val_spin.setRange(0, 100)
        self.val_spin.setValue(20)
        self.val_spin.setSuffix("%")
        val_layout.addWidget(val_label)
        val_layout.addWidget(self.val_spin)
        
        # 测试集比例
        test_layout = QHBoxLayout()
        test_label = QLabel("测试集:")
        self.test_spin = QSpinBox()
        self.test_spin.setRange(0, 100)
        self.test_spin.setValue(10)
        self.test_spin.setSuffix("%")
        test_layout.addWidget(test_label)
        test_layout.addWidget(self.test_spin)
        
        # 连接信号
        self.train_spin.valueChanged.connect(self.update_split_values)
        self.val_spin.valueChanged.connect(self.update_split_values)
        self.test_spin.valueChanged.connect(self.update_split_values)
        
        ratio_layout.addLayout(train_layout)
        ratio_layout.addLayout(val_layout)
        ratio_layout.addLayout(test_layout)
        
        self.split_ratio_widget.setLayout(ratio_layout)
        split_layout.addWidget(self.split_ratio_widget)
        
        # 初始化禁用分割比例设置
        self.split_ratio_widget.setEnabled(False)
        
        split_group.setLayout(split_layout)
        left_layout.addWidget(split_group)
        
        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        left_layout.addWidget(self.progress_bar)
        
        # 按钮区域
        button_layout = QHBoxLayout()
        self.import_btn = QPushButton("导入")
        self.import_btn.clicked.connect(self.import_dataset)
        self.import_btn.setEnabled(False)
        self.cancel_btn = QPushButton("取消")
        self.cancel_btn.clicked.connect(self.reject)
        button_layout.addWidget(self.import_btn)
        button_layout.addWidget(self.cancel_btn)
        left_layout.addLayout(button_layout)
        
        left_layout.addStretch()
        
        # 右侧预览区域
        self.right_container = QtWidgets.QWidget()
        right_layout = QtWidgets.QVBoxLayout(self.right_container)
        
        # 图片列表
        self.image_list = QListWidget()
        self.image_list.itemClicked.connect(self.on_image_selected)
        right_layout.addWidget(QLabel("数据集预览"))
        right_layout.addWidget(self.image_list)
        
        right_layout.addStretch()
        
        # 预览区域
        self.preview_widget = DatasetPreviewWidget()
        right_layout.addWidget(self.preview_widget)
        
        self.splitter = QtWidgets.QSplitter(Qt.Horizontal)
        self.splitter.addWidget(self.left_container)
        self.splitter.addWidget(self.right_container)
        self.splitter.setSizes([250, 1000])

        main_layout = QtWidgets.QVBoxLayout(self)
        main_layout.addWidget(self.splitter)
        
        self.setLayout(main_layout)

    def browse_dataset(self):
        """浏览并选择数据集路径"""
        path = QFileDialog.getExistingDirectory(self, "选择数据集目录")
        if path:
            self.path_edit.setText(path)
            self.validate_dataset(path)

    def validate_dataset(self, path):
        """验证数据集格式和完整性"""
        try:
            format_type = self.format_combo.currentText()
            
            if format_type == "COCO":
                valid, error_msg = self.validate_coco_dataset(path)
            elif format_type == "VOC":
                valid, error_msg = self.validate_voc_dataset(path)
            elif format_type == "YOLO":
                valid, error_msg = self.validate_yolo_dataset(path)
            
            if valid:
                self.update_dataset_info()
                self.import_btn.setEnabled(True)
                self.update_image_list()
            else:
                format_guide = self.get_format_guide(format_type)
                error_message = (
                    f"验证失败: {error_msg}\n\n"
                    f"正确的{format_type}数据集格式应为:\n{format_guide}"
                )
                QMessageBox.warning(self, "验证失败", error_message)
                self.import_btn.setEnabled(False)
                self.image_list.clear()
                self.preview_widget.setText("验证失败")
                
        except Exception as e:
            QMessageBox.critical(self, "错误", f"验证数据集时发生错误：{str(e)}")
            self.import_btn.setEnabled(False)
            self.image_list.clear()
            self.preview_widget.setText("验证失败")

    def get_format_guide(self, format_type):
        """获取不同格式数据集的目录结构说明"""
        if format_type == "COCO":
            return (
                "dataset_root/\n"
                "├── images/\n"
                "│   ├── train2017/\n"
                "│   ├── val2017/\n"
                "│   └── test2017/\n"
                "└── annotations/\n"
                "    ├── instances_train2017.json\n"
                "    ├── instances_val2017.json\n"
                "    └── instances_test2017.json"
            )
        elif format_type == "VOC":
            return (
                "dataset_root/\n"
                "├── Annotations/\n"
                "│   ├── 000001.xml\n"
                "│   └── ...\n"
                "├── JPEGImages/\n"
                "│   ├── 000001.jpg\n"
                "│   └── ...\n"
                "├── ImageSets/\n"
                "│   └── Main/\n"
                "│       ├── train.txt\n"
                "│       ├── val.txt\n"
                "│       └── test.txt\n"
                "└── labels/\n"
                "    ├── 000001.txt\n"
                "    └── ..."
            )
        elif format_type == "YOLO":
            return (
                "dataset_root/\n"
                "├── images/\n"
                "│   ├── train/\n"
                "│   ├── val/\n"
                "│   └── test/\n"
                "├── labels/\n"
                "│   ├── train/\n"
                "│   ├── val/\n"
                "│   └── test/\n"
                "└── data.yaml"
            )
        return ""

    def validate_coco_dataset(self, path):
        """验证COCO格式数据集"""
        try:
            # 检查annotations目录
            ann_path = os.path.join(path, 'annotations')
            if not os.path.exists(ann_path):
                return False, "未找到annotations目录"
                
            # 检查images目录
            img_path = os.path.join(path, 'images')
            if not os.path.exists(img_path):
                return False, "未找到images目录"
                
            # 读取并解析annotations文件
            json_files = [f for f in os.listdir(ann_path) if f.endswith('.json')]
            if not json_files:
                return False, "annotations目录中未找到json文件"
                
            # 读取第一个json文件获取数据集信息
            with open(os.path.join(ann_path, json_files[0])) as f:
                data = json.load(f)
                self.dataset_info = {
                    'format': 'COCO',
                    'images': len(data.get('images', [])),
                    'categories': len(data.get('categories', [])),
                    'annotations': len(data.get('annotations', [])),
                    'path': path
                }
            return True, ""
            
        except Exception as e:
            return False, f"解析COCO数据集时发生错误: {str(e)}"

    def validate_voc_dataset(self, path):
        """验证VOC格式数据集"""
        try:
            # 检查必要的目录
            annotations_path = os.path.join(path, 'Annotations')
            images_path = os.path.join(path, 'JPEGImages')
            
            if not os.path.exists(annotations_path):
                return False, "未找到Annotations目录"
            if not os.path.exists(images_path):
                return False, "未找到JPEGImages目录"
            
            # 统计数据集信息
            xml_files = [f for f in os.listdir(annotations_path) if f.endswith('.xml')]
            if not xml_files:
                return False, "Annotations目录中未找到xml文件"
                
            # 解析第一个XML文件获取类别信息
            categories = set()
            for xml_file in xml_files[:100]:  # 只检查前100个文件
                tree = ET.parse(os.path.join(annotations_path, xml_file))
                root = tree.getroot()
                for obj in root.findall('.//object/name'):
                    categories.add(obj.text)
            
            self.dataset_info = {
                'format': 'VOC',
                'images': len(xml_files),
                'categories': len(categories),
                'annotations': sum(len(ET.parse(os.path.join(annotations_path, f)).findall('.//object')) 
                                 for f in xml_files[:100]),  # 估算值
                'path': path
            }
            return True, ""
            
        except Exception as e:
            return False, f"解析VOC数据集时发生错误: {str(e)}"

    def validate_yolo_dataset(self, path):
        """验证YOLO格式数据集"""
        try:
            print(f"\n正在验证路径: {path}")
            print(f"目录内容: {os.listdir(path)}")
            
            # 检查必要的文件
            data_yaml = os.path.join(path, 'data.yaml')
            images_path = os.path.join(path, 'images')
            labels_path = os.path.join(path, 'labels')
            
            print(f"data.yaml 路径: {data_yaml}")
            print(f"data.yaml 是否存在: {os.path.exists(data_yaml)}")
            print(f"images 目录是否存在: {os.path.exists(images_path)}")
            print(f"labels 目录是存在: {os.path.exists(labels_path)}")
            
            if not os.path.exists(data_yaml):
                return False, f"未找到data.yaml文件，当前检路径: {data_yaml}"
                
            if not os.path.exists(images_path):
                return False, f"未找到images目录，当前检查路径: {images_path}"
            
            if not os.path.exists(labels_path):
                return False, f"未找到labels目录，当前检查路径: {labels_path}"
            
            # 递归检查所有子目录的图片和标注文件
            image_files = []
            label_files = []
            
            # 检查images目录及其子目录
            for root, _, files in os.walk(images_path):
                print(f"检查图片目录: {root}")
                for file in files:
                    if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                        image_files.append(os.path.join(root, file))
            
            # 检查labels目录及其子目录
            for root, _, files in os.walk(labels_path):
                print(f"检查标注目录: {root}")
                for file in files:
                    if file.lower().endswith('.txt'):
                        label_files.append(os.path.join(root, file))
            
            print(f"找到图片文件数量: {len(image_files)}")
            print(f"找到标注文件数量: {len(label_files)}")
            
            if not image_files:
                return False, "未在images目录及其子目录中找到图片文件"
                
            if not label_files:
                return False, "未在labels目录及其子目录中找到标注文件"
            
            # 读取data.yaml
            try:
                with open(data_yaml, 'r', encoding='utf-8') as f:
                    yaml_content = f.read()
                    print(f"data.yaml内容: {yaml_content}")
                    nc_match = re.search(r'nc:\s*(\d+)', yaml_content)
                    if nc_match:
                        num_classes = int(nc_match.group(1))
                        print(f"检测到类别数量: {num_classes}")
                    else:
                        return False, "data.yaml中未找到类别数量(nc)信息"
            except Exception as e:
                return False, f"读取data.yaml出错: {str(e)}"
            
            self.dataset_info = {
                'format': 'YOLO',
                'images': len(image_files),
                'categories': num_classes,
                'annotations': len(label_files),
                'path': path
            }
            return True, ""
                
        except Exception as e:
            print(f"验证过程中出现错误: {str(e)}")
            import traceback
            traceback.print_exc()
            return False, f"解析YOLO数据集时发生错误: {str(e)}"

    def update_dataset_info(self):
        """更新数据集信息显示"""
        if not self.dataset_info:
            return
            
        # 更新表格信息
        self.info_table.setItem(0, 1, QTableWidgetItem(str(self.dataset_info.get('images', 0))))
        self.info_table.setItem(1, 1, QTableWidgetItem(str(self.dataset_info.get('categories', 0))))
        self.info_table.setItem(2, 1, QTableWidgetItem(str(self.dataset_info.get('annotations', 0))))
        
        # 计算数据集大小
        total_size = 0
        for root, _, files in os.walk(self.dataset_info['path']):
            total_size += sum(os.path.getsize(os.path.join(root, f)) for f in files)
        
        size_str = self.format_size(total_size)
        self.info_table.setItem(3, 1, QTableWidgetItem(size_str))

    def format_size(self, size):
        """格式化文件大小显示"""
        for unit in ['B', 'KB', 'MB', 'GB']:
            if size < 1024:
                return f"{size:.2f} {unit}"
            size /= 1024
        return f"{size:.2f} TB"

    def update_split_values(self):
        """更新数据集分割比例"""
        sender = self.sender()
        total = self.train_spin.value() + self.val_spin.value() + self.test_spin.value()
        
        if total != 100:
            # 调整其他比例
            if sender != self.train_spin:
                remaining = 100 - self.val_spin.value() - self.test_spin.value()
                self.train_spin.setValue(max(0, remaining))
            elif sender != self.val_spin:
                remaining = 100 - self.train_spin.value() - self.test_spin.value()
                self.val_spin.setValue(max(0, remaining))
            else:
                remaining = 100 - self.train_spin.value() - self.val_spin.value()
                self.test_spin.setValue(max(0, remaining))

    def import_dataset(self):
        """导入数据集"""
        try:
            self.progress_bar.setVisible(True)
            self.progress_bar.setValue(0)
            
            # 验证数据集分割比例
            total_split = (self.train_spin.value() + 
                          self.val_spin.value() + 
                          self.test_spin.value())
            if total_split != 100:
                raise ValueError(
                    f"数据集分割比例错误\n当前设置：训练集 {self.train_spin.value()}%, "
                    f"验证集 {self.val_spin.value()}%, 测试集 {self.test_spin.value()}%"
                )

            # 准备数据集信息
            dataset_info = {
                'path': self.dataset_info['path'],
                'format': self.format_combo.currentText(),
                'need_split': self.split_checkbox.isChecked(),
                'split': {
                    'train': self.train_spin.value() / 100,
                    'val': self.val_spin.value() / 100,
                    'test': self.test_spin.value() / 100
                }
            }
            
            # 实际处理数据集
            processed_data = self.process_dataset(dataset_info)
            if not processed_data:
                raise Exception("数据集处理失败")
                
            # 更新dataset_info，添加处理后的数据信息
            dataset_info.update(processed_data)
            
            # 显示成功消息
            success_msg = QMessageBox(self)
            success_msg.setIcon(QMessageBox.Information)
            success_msg.setWindowTitle("导入成功")
            success_msg.setText("数据集导入成功！")
            success_msg.setInformativeText(
                f"数据集已成功导入并处理完成：\n"
                f"• 训练集：{processed_data['train_count']} 张图片\n"
                f"• 验证集：{processed_data['val_count']} 张图片\n"
                f"• 测试集：{processed_data['test_count']} 张图片"
            )
            success_msg.exec_()
            
            # 发送信号并关闭对话框
            self.dataset_imported.emit(dataset_info)
            self.accept()
            
        except FileNotFoundError as e:
            error_msg = f"找不到文件或目录：{str(e)}\n\n解决方法：请检查文件路径是否正确，确保所需文件存在"
            self.show_error_message("文件错误", error_msg)
            
        except PermissionError:
            error_msg = "没有足够的权限访问文件或目录\n\n解决方法：请检查文件权限设置，或以管理员身份运行程序"
            self.show_error_message("权限错误", error_msg)
            
        except ValueError as e:
            error_msg = f"{str(e)}\n\n解决方法：请整分割比例，确保三个数据集的比例之和为100%"
            self.show_error_message("参数错误", error_msg)
            
        except Exception as e:
            # 根据错误信息判断具体原因
            error_msg = str(e).lower()
            if "memory" in error_msg:
                msg = "内存不足，无法处理数据集\n\n解决方法：请关闭其他程序释放内存，或减小数据集大小"
            elif "disk space" in error_msg:
                msg = "磁盘空间不足\n\n解决方法：请清理磁盘空间后重试"
            elif "corrupted" in error_msg:
                msg = "数据集文件已损坏\n\n解决方法：请检查数据集完整性，必要时重新下载或准备数据集"
            else:
                msg = f"处理数据集时发生错误：{str(e)}\n\n解决方法：请检查数据集格式是否正确，确保所有必需文件存在"
            
            self.show_error_message("处理错误", msg)
            
        finally:
            self.progress_bar.setVisible(False)

    def show_error_message(self, title, message):
        """显示错误消息对话框"""
        error_dialog = QMessageBox(self)
        error_dialog.setIcon(QMessageBox.Critical)
        error_dialog.setWindowTitle(title)
        error_dialog.setText(message)
        error_dialog.setStandardButtons(QMessageBox.Ok)
        error_dialog.exec_()

    def process_dataset(self, dataset_info):
        """处理数据集，返回处理后的数据信息"""
        try:
            self.progress_bar.setValue(10)
            format_type = dataset_info['format']
            dataset_path = dataset_info['path']
            
            # 创建训练所需的目录结构
            processed_path = os.path.join(dataset_path, 'processed')
            os.makedirs(processed_path, exist_ok=True)
            
            # 添加是否需要重新分割的标志
            dataset_info['need_split'] = self.split_checkbox.isChecked()
            
            # 根据不同格式处理数据
            if format_type == 'YOLO':
                return self.process_yolo_dataset(dataset_info, processed_path)
            elif format_type == 'COCO':
                return self.process_coco_dataset(dataset_info, processed_path)
            elif format_type == 'VOC':
                return self.process_voc_dataset(dataset_info, processed_path)
            else:
                raise Exception(f"不支持的数据集格式: {format_type}")
                
        except Exception as e:
            print(f"处理数据集时出错: {str(e)}")
            import traceback
            traceback.print_exc()
            return None

    def process_yolo_dataset(self, dataset_info, processed_path):
        """处理YOLO格式数据集"""
        try:
            # 初始化进度 - 10%
            self.progress_bar.setValue(10)
            
            # 验证目录结构 - 20%
            images_dir = os.path.join(dataset_info['path'], 'images')
            labels_dir = os.path.join(dataset_info['path'], 'labels')
            
            # 检查必要的目录
            if not os.path.exists(images_dir):
                raise Exception(
                    f"找不到images目录：{images_dir}\n\n"
                    f"请确保数据集目录结构如下：\n"
                    f"dataset/\n"
                    f"├── images/\n"
                    f"└── labels/"
                )
            
            if not os.path.exists(labels_dir):
                raise Exception(
                    f"找不到labels目录：{labels_dir}\n\n"
                    f"请确保数据集目录结构如下：\n"
                    f"dataset/\n"
                    f"├── images/\n"
                    f"└── labels/"
                )
            
            self.progress_bar.setValue(20)

            # 修改创建目标目录的部分 - 30%
            splits = ['train', 'val', 'test']
            for split in splits:
                for subdir in ['images', 'labels']:
                    split_dir = os.path.join(processed_path, split, subdir)
                    os.makedirs(split_dir, exist_ok=True)
                    print(f"创建目录: {split_dir}")
            
            self.progress_bar.setValue(30)

            # 如果不存在，从 self.split_checkbox 控件中获取当前状态（通常是布尔值），并将其添加到 dataset_info 字典中。
            if 'need_split' not in dataset_info:
                dataset_info['need_split'] = self.split_checkbox.isChecked()

            # 使用 get 方法从 dataset_info 字典中获取 need_split 键的值。如果键不存在，默认值为 False。
            if dataset_info.get('need_split', False):  
                # 搜索所有图片文件
                image_files = []
                for root, _, files in os.walk(images_dir):
                    for file in files:
                        if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                            image_files.append(os.path.join(root, file))
                
                if not image_files:
                    raise Exception(
                        f"在目录 {images_dir} 中未找到任何图片文件\n\n"
                        f"支持的图片格式：.jpg, .jpeg, .png, .bmp"
                    )

                # 执行分割逻辑
                train_ratio = dataset_info['split']['train']
                val_ratio = dataset_info['split']['val']
                
                total_images = len(image_files)
                train_size = int(total_images * train_ratio)
                val_size = int(total_images * val_ratio)
                
                # 随机打乱文件列表
                random.shuffle(image_files)
                
                # 分割数据集
                train_files = image_files[:train_size]
                val_files = image_files[train_size:train_size + val_size]
                test_files = image_files[train_size + val_size:]
                
            else:
                # 使用现有的数据集结构
                train_dir = os.path.join(images_dir, 'train')
                val_dir = os.path.join(images_dir, 'val')
                test_dir = os.path.join(images_dir, 'test')
                
                # 检查必要的目录
                if not all(os.path.exists(d) for d in [train_dir, val_dir, test_dir]):
                    raise Exception(
                        "未找到完整的数据集分割目录结构。\n"
                        "请确保数据集包含以下目录结构：\n"
                        "dataset/\n"
                        "├── images/\n"
                        "│   ├── train/\n"
                        "│   ├── val/\n"
                        "│   └── test/\n"
                        "└── labels/\n"
                        "    ├── train/\n"
                        "    ├── val/\n"
                        "    └── test/\n"
                    )
                
                # 获取各子目录下的图片文件
                train_files = [os.path.join(train_dir, f) for f in os.listdir(train_dir)
                             if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
                val_files = [os.path.join(val_dir, f) for f in os.listdir(val_dir)
                            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
                test_files = [os.path.join(test_dir, f) for f in os.listdir(test_dir)
                             if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]

            self.progress_bar.setValue(50)
            
            # 修改文件复制部分 - 60-90%
            subsets = [
                ('train', train_files, 60),
                ('val', val_files, 75),
                ('test', test_files, 90)
            ]
            
            for subset_name, subset_files, progress in subsets:
                # 更新目标目录路径
                subset_images_dir = os.path.join(processed_path, subset_name, 'images')
                subset_labels_dir = os.path.join(processed_path, subset_name, 'labels')
                
                print(f"处理{subset_name}集:")
                print(f"  图片目录: {subset_images_dir}")
                print(f"  标签目录: {subset_labels_dir}")
                
                for img_path in subset_files:
                    # 复制图片
                    dest_img = os.path.join(subset_images_dir, os.path.basename(img_path))
                    shutil.copy2(img_path, dest_img)
                    
                    # 获取图片文件名（不含扩展名）
                    base_name = os.path.splitext(os.path.basename(img_path))[0]
                    
                    # 根据是否需要分割选择不同的标签文件路径
                    if dataset_info['need_split']:
                        # 如果是重新分割，直接从labels目录获取标签文件
                        label_path = os.path.join(labels_dir, f'{base_name}.txt')
                        if not os.path.exists(label_path):
                            # 尝试从子目录中查找
                            for subdir in ['train', 'val', 'test']:
                                temp_path = os.path.join(labels_dir, subdir, f'{base_name}.txt')
                                if os.path.exists(temp_path):
                                    label_path = temp_path
                                    break
                    else:
                        # 如果使用现有分割，从对应的子目录获取标签文件
                        label_path = os.path.join(labels_dir, subset_name, f'{base_name}.txt')
                        if not os.path.exists(label_path):
                            # 尝试从根目录获取
                            root_label_path = os.path.join(labels_dir, f'{base_name}.txt')
                            if os.path.exists(root_label_path):
                                label_path = root_label_path
                
                    if os.path.exists(label_path):
                        dest_label = os.path.join(subset_labels_dir, f'{base_name}.txt')
                        try:
                            shutil.copy2(label_path, dest_label)
                            # print(f"  复制文件: {os.path.basename(img_path)} -> {subset_name}")
                        except Exception as e:
                            print(f"  警告：复制标签文件失败 {label_path}: {str(e)}")
                    else:
                        print(f"  警告：找不到图片 {img_path} 对应的标签文件")
                
                self.progress_bar.setValue(progress)
            
            # 完成处理 - 100%
            self.progress_bar.setValue(100)
            
            result = {
                'processed_path': processed_path,
                'train_count': len(train_files),
                'val_count': len(val_files),
                'test_count': len(test_files),
                'format': 'YOLO',
                'stats': {
                    'images': len(train_files) + len(val_files) + len(test_files),
                    'categories': self.get_category_count(labels_dir)
                }
            }
            
            print(f"处理完成，返回数据集信息: {result}")
            return result
                
        except Exception as e:
            error_msg = str(e)
            if not ("找不到" in error_msg or "未找到" in error_msg):
                error_msg = (
                    f"处理YOLO数据集时出错：{str(e)}\n\n"
                    f"解决方法：\n"
                    f"1. 检查数据集目录结构是否正确\n"
                    f"2. 确保images和labels目录中有对应的文件\n"
                    f"3. 验证文件权限和磁盘空间"
                )
            raise Exception(error_msg)

    def get_category_count(self, labels_dir):
        """获取数据集中的类别数量"""
        try:
            # 读取所有标签文件
            class_ids = set()
            for root, _, files in os.walk(labels_dir):
                for file in files:
                    if file.endswith('.txt'):
                        with open(os.path.join(root, file), 'r') as f:
                            for line in f:
                                class_id = int(line.split()[0])
                                class_ids.add(class_id)
            
            # 返回最大类别ID + 1（因为类别ID从0开始）
            return max(class_ids) + 1 if class_ids else 0
            
        except Exception as e:
            print(f"Warning: Error counting categories: {str(e)}")
            return 0

    def process_coco_dataset(self, dataset_info, processed_path):
        """处理COCO格式数据集"""
        # TODO: 实现COCO格式数据集的处理
        pass

    def process_voc_dataset(self, dataset_info, processed_path):
        """处理VOC格式数据集"""
        # TODO: 实现VOC格式数据集的处理
        pass

    def on_format_changed(self):
        """当数据集格式改变时重新验证"""
        if self.path_edit.text() != "未选择":
            self.validate_dataset(self.path_edit.text())

    def update_image_list(self):
        """更新图片列表"""
        self.image_list.clear()
        images_path = os.path.join(self.dataset_info['path'], 'images')
        
        # 递归获取所有图片文件
        for root, _, files in os.walk(images_path):
            for file in files:
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    image_path = os.path.join(root, file)
                    relative_path = os.path.relpath(image_path, images_path)
                    self.image_list.addItem(relative_path)

    def on_image_selected(self, item):
        """处理图片选择事件"""
        try:
            # 获取图片完整路径
            relative_path = item.text()
            if '\\' in relative_path:  # Windows路径
                relative_path = relative_path.replace('\\', '/')
                
            image_path = os.path.join(self.dataset_info['path'], 'images', relative_path)
            
            # 构造对应的标注文件路径
            label_path = os.path.join(
                self.dataset_info['path'],
                'labels',
                os.path.dirname(relative_path),
                os.path.splitext(os.path.basename(relative_path))[0] + '.txt'
            )
            
            print(f"选择的图片: {relative_path}")
            print(f"完整图片路径: {image_path}")
            print(f"标注文件路径: {label_path}")
            
            if not os.path.exists(image_path):
                raise Exception(f"图片文件不存在: {image_path}")
                
            # 更新预览
            self.preview_widget.set_image(image_path, label_path)
            
        except Exception as e:
            print(f"预览错误详情: {str(e)}")
            import traceback
            traceback.print_exc()
            QMessageBox.warning(self, "预览错误", f"无法预览图片: {str(e)}")

    def accept(self):
        """确认导入"""
        try:
            if not hasattr(self, 'dataset_info') or not self.dataset_info:
                raise ValueError("未选择数据集")
                
            # 处理数据集
            processed_path = os.path.join(self.dataset_info['path'], 'processed')
            
            if self.dataset_info['format'] == 'YOLO':
                result = self.process_yolo_dataset(self.dataset_info, processed_path)
            elif self.dataset_info['format'] == 'COCO':
                result = self.process_coco_dataset(self.dataset_info, processed_path)
            elif self.dataset_info['format'] == 'VOC':
                result = self.process_voc_dataset(self.dataset_info, processed_path)
                
            # 发送数据集导入完成信号
            print(f"发送数据集导入完成信号，数据: {result}")  # 添加日志
            self.dataset_imported.emit(result)
            
            # 显示成功消息
            QMessageBox.information(
                self,
                "导入成功",
                f"数据集已成功导入！\n"
                f"训练集：{result['train_count']} 张图片\n"
                f"验证集：{result['val_count']} 张图片\n"
                f"测试集：{result['test_count']} 张图片"
            )
            
            super().accept()
            
        except Exception as e:
            QMessageBox.critical(self, "错误", str(e))

    def on_split_checkbox_changed(self, state):
        """处理分割选项复选框状态改变"""
        self.split_ratio_widget.setEnabled(state == Qt.Checked)

# 在文件末尾加以下代码
if __name__ == "__main__":
    import sys
    from PyQt5.QtWidgets import QApplication
    
    def on_dataset_imported(dataset_info):
        """处理数据集导入完成的回调函数"""
        print("数据集导入成功！")
        print("数据集信息：")
        print(f"路径: {dataset_info['path']}")
        print(f"格式: {dataset_info['format']}")
        print(f"分割比例: 训练集 {dataset_info['split']['train']*100}%, "
              f"验证集 {dataset_info['split']['val']*100}%, "
              f"测试集 {dataset_info['split']['test']*100}%")
        print("统计信息:")
        print(f"- 图像数量: {dataset_info['stats']['images']}")
        print(f"- 类别数量: {dataset_info['stats']['categories']}")
        print(f"- 标注数量: {dataset_info['stats']['annotations']}")
    
    # 创建应用程序
    app = QApplication(sys.argv)
    
    # 创建并显示窗口
    dialog = DatasetImportDialog()
    dialog.dataset_imported.connect(on_dataset_imported)
    dialog.show()
    
    # 运行应用程序
    sys.exit(app.exec_())