#############################
import qtpy
import sys
from PyQt5.QtWidgets import *
from PyQt5.QtWidgets import QMenu
from PyQt5.QtGui import QIcon
from PyQt5.QtCore import Qt, QObject
import matplotlib
import matplotlib.font_manager as fm
import os

from widget.project_widget import ProjectWidget
from widget.TukuWidget import TukuWidget
from labelme.config import get_default_config
from labelme.lable_widget import LableWidget
from widget.dataset_import_widget import DatasetImportDialog
from widget.label_visualizer import LabelVisualizerWidget
from widget.train_widget import TrainWidget
from widget.valid_widget import ValidWidget
from widget.export_widget import ExportWidget
from widget.setting_widget import SettingWidget
from widget.help_widget import HelpWidget

# import qdarktheme  #  py3.10以上版本不可用
from qdarkstyle import load_stylesheet_pyqt5
#from qt_material import apply_stylesheet

RESOURCE_DIR = "./resource/"

# Windows系统字体目录
font_dir = 'C:/Windows/Fonts'
font_files = fm.findSystemFonts(fontpaths=[font_dir])

# 添加每一个字体
for font_file in font_files:
    try:
        fm.fontManager.addfont(font_file)
        if 'simhei.ttf' in font_file.lower():
            print(f"找到并添加了SimHei字体: {font_file}")
    except:
        print(f"无法添加字体: {font_file}")

# 直接设置字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans', 'Bitstream Vera Sans']
matplotlib.rcParams['axes.unicode_minus'] = False
print("字体设置已更新")

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("智能检测训练平台")
        self.setGeometry(100, 100, 1600, 900)
        self.setWindowIcon(QIcon(RESOURCE_DIR + "icons/ai_defect.svg"))

        # 创建导航条
        self.toolbar = QWidget()
        self.toolbar_layout = QHBoxLayout(self.toolbar)
        self.toolbar_layout.setContentsMargins(0, 0, 0, 0)
        self.toolbar_layout.setSpacing(0)

        self.central_widget = QStackedWidget()
        self.setCentralWidget(self.central_widget)

        self.project_view = ProjectWidget()
        self.central_widget.addWidget(self.project_view)

        image_dir = "D:/WorkCode/CVIS/data/VOCdevkitCrop256/VOC2007/JPEGImages"
        self.tuku_view = TukuWidget(image_dir)
        self.central_widget.addWidget(self.tuku_view)

        config = get_default_config()
        filename = None
        output_file = None
        output_dir = None
        self.label_view = LableWidget(
            config=config,
            filename=filename,
            output_file=output_file,
            output_dir=output_dir,
        )
        self.central_widget.addWidget(self.label_view)

        self.train_view = TrainWidget()
        self.central_widget.addWidget(self.train_view)

        self.dataset_view = LabelVisualizerWidget()
        self.central_widget.addWidget(self.dataset_view)
        self.dataset_import_dialog = DatasetImportDialog()
        self.central_widget.addWidget(self.dataset_import_dialog)

        self.valid_view = ValidWidget()
        self.central_widget.addWidget(self.valid_view)

        self.export_view = ExportWidget()
        self.central_widget.addWidget(self.export_view)

        self.create_toolbar_buttons()

        # 设置布局
        main_layout = QVBoxLayout()
        main_layout.addWidget(self.toolbar)
        main_layout.addWidget(self.central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        container = QWidget()
        container.setLayout(main_layout)
        self.setCentralWidget(container)

        # 连接数据集导入完成信号
        self.dataset_import_dialog.dataset_imported.connect(self.on_dataset_imported)

        # 连接训练完成信号
        self.train_view.training_completed.connect(self.on_training_completed)

    def create_toolbar_buttons(self):
        self.project_button = QToolButton()
        self.project_button.setText("项目")
        project_icon_filename = RESOURCE_DIR + "icons/project.svg"
        self.project_button.setIcon(QIcon(project_icon_filename))
        self.project_button.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        self.project_button.clicked.connect(self.show_project)
        self.toolbar_layout.addWidget(self.project_button)

        self.tuku_button = QToolButton()
        self.tuku_button.setText("图库")
        tuku_icon_filename = RESOURCE_DIR + "icons/tuku.svg"
        self.tuku_button.setIcon(QIcon(tuku_icon_filename))
        self.tuku_button.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        self.tuku_button.clicked.connect(self.show_tuku)
        self.toolbar_layout.addWidget(self.tuku_button)

        self.label_button = QToolButton()
        self.label_button.setText("标注")
        label_icon_filename = RESOURCE_DIR + "icons/label.svg"
        self.label_button.setIcon(QIcon(label_icon_filename))
        self.label_button.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        self.label_button.clicked.connect(self.show_label)
        self.toolbar_layout.addWidget(self.label_button)

        self.dataset_button = QToolButton()
        self.dataset_button.setText("数据")
        self.dataset_button.setIcon(QIcon(RESOURCE_DIR + 'icons/dataset.svg'))
        self.dataset_button.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        self.dataset_button.clicked.connect(self.show_dataset)
        self.toolbar_layout.addWidget(self.dataset_button)

        self.train_button = QToolButton()
        self.train_button.setText("训练")
        self.train_button.setIcon(QIcon(RESOURCE_DIR + 'icons/train.svg'))
        self.train_button.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        self.train_button.clicked.connect(self.show_train)
        self.toolbar_layout.addWidget(self.train_button)

        self.valid_button = QToolButton()
        self.valid_button.setText("评估")
        self.valid_button.setIcon(QIcon(RESOURCE_DIR + 'icons/valid.svg'))
        self.valid_button.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        self.valid_button.clicked.connect(self.show_valid)
        self.toolbar_layout.addWidget(self.valid_button)

        # 添加 Export 按钮
        self.export_button = QToolButton()
        self.export_button.setText("导出")
        self.export_button.setIcon(QIcon(RESOURCE_DIR + 'icons/export.svg'))
        self.export_button.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        self.export_button.clicked.connect(self.show_export)
        self.toolbar_layout.addWidget(self.export_button)

        # 添加一个伸展项以填充剩余空间
        self.toolbar_layout.addStretch()

        # 添加帮助按钮
        self.help_button = QToolButton()
        self.help_button.setText("帮助")
        self.help_button.setIcon(QIcon(RESOURCE_DIR + 'icons/help.svg'))
        self.help_button.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        self.help_button.clicked.connect(self.show_help)
        self.toolbar_layout.addWidget(self.help_button)

        # 添加设置按钮
        self.setting_button = QToolButton()
        self.setting_button.setText("设置")
        self.setting_button.setIcon(QIcon(RESOURCE_DIR + 'icons/setting.svg'))
        self.setting_button.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        self.setting_button.clicked.connect(self.show_settings)
        self.toolbar_layout.addWidget(self.setting_button)

    def show_project(self):
        self.central_widget.setCurrentWidget(self.project_view)

    def show_tuku(self):
        self.central_widget.setCurrentWidget(self.tuku_view)

    def show_label(self):
        self.central_widget.setCurrentWidget(self.label_view)

    def show_train(self):
        self.central_widget.setCurrentWidget(self.train_view)

    def show_dataset(self):
        self.central_widget.setCurrentWidget(self.dataset_view)
        self.central_widget.setCurrentIndex(self.central_widget.indexOf(self.dataset_import_dialog))

    def show_valid(self):
        self.central_widget.setCurrentWidget(self.valid_view)

    def show_export(self):
        self.central_widget.setCurrentWidget(self.export_view)

    def show_settings(self):
        self.settings_window = SettingWidget()
        self.settings_window.setWindowTitle("设置")
        self.settings_window.setModal(True)
        self.settings_window.exec_()

    def show_help(self):
        self.help_widget = HelpWidget(self)
        self.help_widget.show(self.help_button)

    def on_dataset_imported(self, dataset_info):
        """处理数据集导入完成后的操作"""
        try:
            # 更新训练窗口的数据集信息
            self.train_view.set_dataset(dataset_info)
            # 同时更新验证窗口的数据集信息
            self.valid_view.set_dataset(dataset_info)
            
            # 切换到训练窗口
            self.show_train()
            
        except Exception as e:
            QMessageBox.critical(self, "错误", f"设置训练数据集时发生错误：{str(e)}")

    def on_training_completed(self, train_results):
        """
        处理训练完成后的操作
        Args:
            train_results: 训练结果，包含性能指标
        """
        try:
            # 更新导出界面的性能指标
            self.export_view.set_train_metrics(train_results)
            
        except Exception as e:
            QMessageBox.critical(self, "错误", f"更新性能指标时发生错误：{str(e)}")

if __name__ == "__main__":
    import os
    app = QApplication(sys.argv)
    # qdarktheme.setup_theme("light")
    # Apply the dark theme
    # app.setStyleSheet(load_stylesheet_pyqt5())
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
