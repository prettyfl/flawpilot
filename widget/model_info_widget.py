from PyQt5 import QtWidgets
from PyQt5.QtCore import Qt

class ModelInfoWidget(QtWidgets.QGroupBox):
    def __init__(self, title="模型信息与性能", parent=None):
        super().__init__(title, parent)
        self.setupUi()
        self.reset_info()

    def setupUi(self):
        """初始化UI"""
        layout = QtWidgets.QVBoxLayout(self)

        # 模型基本信息
        self.model_info_label = QtWidgets.QLabel()
        self.model_info_label.setWordWrap(True)
        layout.addWidget(self.model_info_label)

        # 性能信息
        self.performance_info_label = QtWidgets.QLabel()
        self.performance_info_label.setWordWrap(True)
        layout.addWidget(self.performance_info_label)

        # 总体评估指标表格
        self.metrics_table = QtWidgets.QTableWidget(3, 2)
        self.metrics_table.setHorizontalHeaderLabels(["指标", "数值"])
        self.metrics_table.setItem(0, 0, QtWidgets.QTableWidgetItem("mAP@0.5"))
        self.metrics_table.setItem(1, 0, QtWidgets.QTableWidgetItem("mAP@0.5:0.95"))
        self.metrics_table.setItem(2, 0, QtWidgets.QTableWidgetItem("推理速度"))
        self.metrics_table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.metrics_table)

        # 类别详细指标表格
        self.class_metrics_table = QtWidgets.QTableWidget()
        self.class_metrics_table.setColumnCount(7)
        self.class_metrics_table.setHorizontalHeaderLabels([
            "类别", "图片数", "实例数", "Box(P)", "R", "mAP50", "mAP50-95"
        ])
        # 设置表格列宽
        header = self.class_metrics_table.horizontalHeader()
        for i in range(7):
            header.setSectionResizeMode(i, QtWidgets.QHeaderView.ResizeToContents)
        layout.addWidget(self.class_metrics_table)

        self.setLayout(layout)

    def reset_info(self):
        """重置所有显示信息"""
        self.model_info_label.setText("模型信息：未加载")
        self.performance_info_label.setText("推理性能：未测试")
        for row in range(self.metrics_table.rowCount()):
            self.metrics_table.setItem(row, 1, QtWidgets.QTableWidgetItem(""))
        self.class_metrics_table.setRowCount(0)

    def update_model_info(self, model_stats):
        """更新模型信息显示"""
        try:
            self.model_info_label.setText(
                f"模型类型：{model_stats.get('model_type', 'YOLOv8')}\n"
                f"输入尺寸：{model_stats.get('size', '640x640')}\n"
                f"参数量：{model_stats.get('params', 0):,} parameters\n"
                f"计算量：{model_stats.get('gflops', 0.0):.1f} GFLOPs\n"
            )
        except Exception as e:
            print(f"更新模型信息时发生错误: {str(e)}")
            self.model_info_label.setText(
                "模型类型：YOLOv8\n"
                "输入尺寸：640x640\n"
                "参数量：0 parameters\n"
                "计算量：0.0 GFLOPs\n"
            )

    def update_performance_info(self, performance_stats):
        """更新性能信息
        Args:
            performance_stats (dict): 包含性能统计信息的字典
                                    {'preprocess': float, 'inference': float,
                                     'loss': float, 'postprocess': float}
        """
        try:
            # 使用 get 方法获取性能统计数据，提供默认值
            preprocess_time = performance_stats.get('preprocess', 0.0)
            inference_time = performance_stats.get('inference', 0.0)
            postprocess_time = performance_stats.get('postprocess', 0.0)
            fps = performance_stats.get('fps', 0.0)
            
            performance_text = (
                f"预处理：{preprocess_time:.1f}ms\n"
                f"推理：{inference_time:.1f}ms\n"
                f"后处理：{postprocess_time:.1f}ms\n"
                f"FPS：{fps:.1f}\n"
            )
            
            # 更新性能信息显示
            self.performance_info_label.setText(performance_text)
            
            # 打印调试信息
            print("Performance stats:", performance_stats)
            print("Updated performance text:", performance_text)
            
        except Exception as e:
            print(f"Error updating performance info: {str(e)}")
            # 发生错误时显示默认值
            default_text = (
                "预处理：0.0ms\n"
                "推理：0.0ms\n"
                "后处理：0.0ms\n"
                "FPS：0.0\n"
            )
            self.performance_info_label.setText(default_text)

    def update_metrics(self, metrics):
        """更新评估指标
        Args:
            metrics (dict): 包含评估指标的字典
                          {'mAP50': float, 'mAP50-95': float, 'inference_time': float}
        """
        try:
            # 打印接收到的指标，用于调试
            print("Received metrics:", metrics)
            
            # 获取指标，使用get方法设置默认值，避免KeyError
            map50 = metrics.get('metrics/mAP50(B)', 0.0)  # YOLOv8的新键名
            if map50 == 0.0:  # 如果找不到新键名，尝试旧键名
                map50 = metrics.get('mAP50', 0.0)
                
            map50_95 = metrics.get('metrics/mAP50-95(B)', 0.0)
            if map50_95 == 0.0:
                map50_95 = metrics.get('mAP50-95', 0.0)
                
            precision = metrics.get('metrics/precision(B)', 0.0)
            if precision == 0.0:
                precision = metrics.get('precision', 0.0)
                
            recall = metrics.get('metrics/recall(B)', 0.0)
            if recall == 0.0:
                recall = metrics.get('recall', 0.0)
                
            # 更新表格内容
            self.metrics_table.setItem(0, 1, QtWidgets.QTableWidgetItem(f"{map50:.3f}"))
            self.metrics_table.setItem(1, 1, QtWidgets.QTableWidgetItem(f"{map50_95:.3f}"))
            self.metrics_table.setItem(2, 1, QtWidgets.QTableWidgetItem(f"{precision:.3f}"))
            self.metrics_table.setItem(3, 1, QtWidgets.QTableWidgetItem(f"{recall:.3f}"))
            
            # 如果有速度相关指标
            if 'speed' in metrics:
                speed = metrics['speed']
                self.metrics_table.setItem(4, 1, QtWidgets.QTableWidgetItem(f"{speed:.1f} ms"))
                
            # 如果有FPS相关指标
            fps = metrics.get('fps', 0.0)
            if fps > 0:
                self.metrics_table.setItem(5, 1, QtWidgets.QTableWidgetItem(f"{fps:.1f}"))
                
        except Exception as e:
            print(f"Error updating metrics: {str(e)}")
            # 在出错时设置默认值
            default_metrics = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            for i, value in enumerate(default_metrics):
                self.metrics_table.setItem(i, 1, QtWidgets.QTableWidgetItem(f"{value:.3f}"))

    def update_class_metrics(self, class_metrics):
        """更新每个类别的详细指标
        Args:
            class_metrics (list): 包含每个类别指标的列表
                                [
                                    {
                                        'name': str,          # 类别名称
                                        'images': int,        # 图片数量
                                        'instances': int,     # 实例数量
                                        'precision': float,   # Box(P)
                                        'recall': float,      # R
                                        'map50': float,       # mAP50
                                        'map50_95': float    # mAP50-95
                                    },
                                    ...
                                ]
        """
        self.class_metrics_table.setRowCount(len(class_metrics))
        
        for row, metrics in enumerate(class_metrics):
            # 设置类别名称
            self.class_metrics_table.setItem(
                row, 0, QtWidgets.QTableWidgetItem(metrics['name']))
            # 设置图片数
            self.class_metrics_table.setItem(
                row, 1, QtWidgets.QTableWidgetItem(str(metrics['images'])))
            # 设置实例数
            self.class_metrics_table.setItem(
                row, 2, QtWidgets.QTableWidgetItem(str(metrics['instances'])))
            # 设置Box(P)
            self.class_metrics_table.setItem(
                row, 3, QtWidgets.QTableWidgetItem(f"{metrics['precision']:.3f}"))
            # 设置R
            self.class_metrics_table.setItem(
                row, 4, QtWidgets.QTableWidgetItem(f"{metrics['recall']:.3f}"))
            # 设置mAP50
            self.class_metrics_table.setItem(
                row, 5, QtWidgets.QTableWidgetItem(f"{metrics['map50']:.3f}"))
            # 设置mAP50-95
            self.class_metrics_table.setItem(
                row, 6, QtWidgets.QTableWidgetItem(f"{metrics['map50_95']:.3f}"))

    def get_metrics(self):
        """获取所有指标数据"""
        metrics = {}
        
        # 从性能信息标签获取数据
        performance_text = self.performance_info_label.text()
        for line in performance_text.split('\n'):
            if ':' in line:
                key, value = line.split(':', 1)
                metrics[key.strip()] = value.strip()
        
        # 从模型信息标签获取数据        
        model_text = self.model_info_label.text()
        for line in model_text.split('\n'):
            if ':' in line:
                key, value = line.split(':', 1)
                metrics[key.strip()] = value.strip()
                
        return metrics
  