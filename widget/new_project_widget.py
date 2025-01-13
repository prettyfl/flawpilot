import sys
import os
import json
import datetime
from PyQt5.QtWidgets import (QApplication, QWidget, QVBoxLayout, QGridLayout, 
                            QLabel, QPushButton, QLineEdit, QTextEdit, QFileDialog, 
                            QCheckBox, QHBoxLayout, QMessageBox, QFrame, QGroupBox)
from PyQt5.QtGui import QIcon, QFont
from PyQt5.QtCore import Qt

class NewProjectWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.selected_method = None
        self.initUI()

    def initUI(self):
        self.setWindowTitle("创建新项目")
        self.setGeometry(100, 100, 1000, 700)
        self.setStyleSheet("""
            QGroupBox {
                border: 2px solid #cccccc;
                border-radius: 6px;
                margin-top: 12px;
                font-weight: bold;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
            }
            QPushButton {
                padding: 8px;
                border-radius: 4px;
                min-height: 30px;
            }
            QPushButton:hover {
                background-color: #e6e6e6;
            }
            QLineEdit, QTextEdit {
                padding: 8px;
                border: 1px solid #cccccc;
                border-radius: 4px;
            }
        """)

        main_layout = QVBoxLayout(self)
        main_layout.setSpacing(20)

        # 1. 项目基本信息组
        basic_info_group = QGroupBox("项目基本信息")
        basic_info_layout = QVBoxLayout()
        
        # 项目名称
        name_layout = QHBoxLayout()
        project_name_label = QLabel("项目名称:")
        self.project_name_input = QLineEdit()
        self.project_name_input.setPlaceholderText("输入项目名称")
        name_layout.addWidget(project_name_label, 1)
        name_layout.addWidget(self.project_name_input, 4)
        basic_info_layout.addLayout(name_layout)

        # 项目路径
        path_layout = QHBoxLayout()
        project_path_label = QLabel("项目路径:")
        self.project_path_input = QLineEdit()
        self.project_path_input.setPlaceholderText("选择项目保存路径")
        browse_button = QPushButton("浏览...")
        browse_button.clicked.connect(self.browse_files)
        path_layout.addWidget(project_path_label, 1)
        path_layout.addWidget(self.project_path_input, 3)
        path_layout.addWidget(browse_button, 1)
        basic_info_layout.addLayout(path_layout)

        # 项目描述
        desc_layout = QVBoxLayout()
        project_desc_label = QLabel("项目描述:")
        self.project_desc_input = QTextEdit()
        self.project_desc_input.setPlaceholderText("输入项目描述信息")
        self.project_desc_input.setMaximumHeight(100)
        desc_layout.addWidget(project_desc_label)
        desc_layout.addWidget(self.project_desc_input)
        basic_info_layout.addLayout(desc_layout)
        
        basic_info_group.setLayout(basic_info_layout)
        main_layout.addWidget(basic_info_group)

        # 2. 项目类型选择组
        method_group = QGroupBox("选择项目类型")
        method_layout = QGridLayout()
        
        self.method_buttons = {}
        methods = [
            ("classification", "分类", "用于图像分类任务"),
            ("anomaly", "异常检测", "用于检测异常或缺陷"),
            ("detection_aligned", "对象检测(轴对齐)", "使用矩形框进行目标检测"),
            ("detection_free", "对象检测(自由)", "使用旋转框进行目标检测"),
            ("segmentation", "语义分割", "进行像素级别的分割"),
            ("instance", "实例分割", "进行实例级别的分割"),
            ("ocr", "Deep OCR", "文字识别与提取")
        ]

        for i, (key, text, tooltip) in enumerate(methods):
            btn = QPushButton(text)
            btn.setCheckable(True)
            btn.setToolTip(tooltip)
            btn.clicked.connect(lambda checked, k=key: self.method_selected(k))
            self.method_buttons[key] = btn
            method_layout.addWidget(btn, i // 3, i % 3)

        method_group.setLayout(method_layout)
        main_layout.addWidget(method_group)

        # 3. 附加选项
        options_group = QGroupBox("附加选项")
        options_layout = QVBoxLayout()
        self.save_paths_checkbox = QCheckBox("保存对应于项目的图像路径")
        self.save_paths_checkbox.setToolTip("选中此项将保存图像的原始路径信息")
        options_layout.addWidget(self.save_paths_checkbox)
        options_group.setLayout(options_layout)
        main_layout.addWidget(options_group)

        # 4. 底部按钮
        button_layout = QHBoxLayout()
        button_layout.addStretch()
        
        cancel_button = QPushButton("取消")
        cancel_button.clicked.connect(self.close)
        create_button = QPushButton("创建项目")
        create_button.clicked.connect(self.create_project)
        create_button.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50;
                color: white;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
        """)
        
        button_layout.addWidget(cancel_button)
        button_layout.addWidget(create_button)
        main_layout.addLayout(button_layout)

    def method_selected(self, key):
        # 取消其他按钮的选中状态
        for k, btn in self.method_buttons.items():
            if k != key:
                btn.setChecked(False)
        self.selected_method = key

    def browse_files(self):
        folder_path = QFileDialog.getExistingDirectory(self, "选择项目路径")
        if folder_path:
            self.project_path_input.setText(folder_path)

    def create_project(self):
        # 验证必填项
        if not self.project_name_input.text():
            QMessageBox.warning(self, "警告", "请输入项目名称")
            return
        if not self.project_path_input.text():
            QMessageBox.warning(self, "警告", "请选择项目路径")
            return
        if not self.selected_method:
            QMessageBox.warning(self, "警告", "请选择项目类型")
            return

        project_path = os.path.join(self.project_path_input.text(), self.project_name_input.text())
        
        try:
            # 创建项目目录结构
            directories = {
                'data': {
                    'raw': None,
                    'processed': None,
                    'labels': None,
                },
                'models': {
                    'checkpoints': None,
                    'exported': None,
                },
                'runs': {
                    'train': None,
                    'val': None,
                },
                'outputs': {
                    'visualizations': None,
                    'predictions': None,
                },
                'configs': None,
                'logs': None,
            }
            
            def create_directory_structure(base_path, structure):
                for name, substructure in structure.items():
                    path = os.path.join(base_path, name)
                    os.makedirs(path, exist_ok=True)
                    if isinstance(substructure, dict):
                        create_directory_structure(path, substructure)
            
            create_directory_structure(project_path, directories)
            
            # 保存项目配置
            config_file = os.path.join(project_path, 'configs', 'project_config.json')
            project_config = {
                'project': {
                    'name': self.project_name_input.text(),
                    'description': self.project_desc_input.toPlainText(),
                    'type': self.selected_method,
                    'created_at': datetime.datetime.now().isoformat(),
                    'last_modified': datetime.datetime.now().isoformat(),
                    'version': '1.0.0',
                    'save_image_paths': self.save_paths_checkbox.isChecked()
                },
                'paths': {
                    'project_root': project_path,
                    'data': {
                        'raw': os.path.join(project_path, 'data', 'raw'),
                        'processed': os.path.join(project_path, 'data', 'processed'),
                        'labels': os.path.join(project_path, 'data', 'labels')
                    },
                    'models': {
                        'checkpoints': os.path.join(project_path, 'models', 'checkpoints'),
                        'exported': os.path.join(project_path, 'models', 'exported')
                    },
                    'outputs': {
                        'visualizations': os.path.join(project_path, 'outputs', 'visualizations'),
                        'predictions': os.path.join(project_path, 'outputs', 'predictions')
                    }
                },
                'settings': {
                    'task_type': self.selected_method,
                    'model_config': {
                        'backbone': None,
                        'pretrained': True,
                        'num_classes': None
                    },
                    'training_config': {
                        'batch_size': 32,
                        'num_epochs': 100,
                        'learning_rate': 0.001,
                        'optimizer': 'adam'
                    }
                }
            }
            
            with open(config_file, 'w', encoding='utf-8') as f:
                json.dump(project_config, f, indent=4, ensure_ascii=False)
                
            QMessageBox.information(self, "成功", "项目创建成功！")
            self.close()
            
        except Exception as e:
            QMessageBox.critical(self, "错误", f"创建项目失败：{str(e)}")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = NewProjectWidget()
    window.show()
    sys.exit(app.exec_())