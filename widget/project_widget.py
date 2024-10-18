import sys
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt
from widget.new_project_widget import NewProjectWidget
from PyQt5.QtWidgets import QApplication, QWidget, QDesktopWidget


class ProjectWidget(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle('Project Widget')
        self.resize(800, 600)

        self.left_container = QtWidgets.QWidget()
        self.left_layout = QtWidgets.QVBoxLayout(self.left_container)

        self.new_project_button = QtWidgets.QPushButton('新建项目(N)...')
        self.new_project_button.clicked.connect(self.open_new_project_widget)
        self.left_layout.addWidget(self.new_project_button)

        self.open_project_button = QtWidgets.QPushButton('打开项目(O)...')
        self.left_layout.addWidget(self.open_project_button)

        self.info_label = QtWidgets.QLabel('没有选定的项目。\n\n可点击上面的按钮创建新项目或打开已有项目，\n或选择右侧显示的最近使用的项目。')
        self.left_layout.addWidget(self.info_label)

        self.right_container = QtWidgets.QWidget()
        self.right_layout = QtWidgets.QVBoxLayout(self.right_container)

        self.recent_projects_label = QtWidgets.QLabel('最近的项目：')
        self.right_layout.addWidget(self.recent_projects_label)

        self.recent_projects_list = QtWidgets.QListWidget()
        self.right_layout.addWidget(self.recent_projects_list)
        self.right_layout.addStretch()

        self.splitter = QtWidgets.QSplitter(Qt.Horizontal)
        self.splitter.addWidget(self.left_container)
        self.splitter.addWidget(self.right_container)
        self.splitter.setSizes([250, 1000])

        self.main_layout = QtWidgets.QVBoxLayout(self)
        self.main_layout.addWidget(self.splitter)

    def open_new_project_widget(self):
        self.new_project_window = NewProjectWidget()
        qr = self.new_project_window.frameGeometry()
        cp = QDesktopWidget().availableGeometry().center()
        qr.moveCenter(cp)
        self.new_project_window.move(qr.topLeft())
        self.new_project_window.show()

if __name__ == '__main__':
    app = QApplication(sys.argv)

    widget = ProjectWidget()
    widget.show()

    sys.exit(app.exec_())
