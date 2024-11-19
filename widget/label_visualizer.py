from PyQt5.QtWidgets import QLabel
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QPixmap, QPainter, QPen, QColor, QImage
import cv2
import os
import numpy as np

class LabelVisualizerWidget(QLabel):
    """标注可视化组件，用于显示图片和标注框"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(400, 400)
        self.setAlignment(Qt.AlignCenter)
        self.setText("等待图片...")
        
        # 图像和标注相关属性
        self.boxes = []  # 标注框列表：[(x, y, w, h), ...]
        self.current_image = None  # 当前显示的图片
        self.original_size = None  # 原始图片尺寸
        self.class_names = None  # 类别名称列表
        self.class_colors = None  # 类别颜色列表
        
        # 显示选项
        self.show_labels = True  # 是否显示类别标签
        self.line_thickness = 2  # 边框粗细
        self.font_scale = 0.5  # 字体大小
        
    def set_class_info(self, class_names=None, class_colors=None):
        """设置类别信息"""
        self.class_names = class_names
        self.class_colors = class_colors
        
        # 如果没有提供颜色，则随机生成
        if class_names and not class_colors:
            np.random.seed(42)
            self.class_colors = [
                tuple(map(int, np.random.randint(0, 255, 3)))
                for _ in range(len(class_names))
            ]
    
    def set_image(self, image_path, label_path=None):
        """设置要显示的图片和标注"""
        try:
            print(f"\n正在加载图片: {image_path}")
            
            # 读取图片
            image = cv2.imread(image_path)
            if image is None:
                raise Exception(f"无法读取图片: {image_path}")
            
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            self.original_size = image.shape[:2]  # (height, width)
            height, width = self.original_size
            
            # 清除之前的标注框
            self.boxes = []
            
            # 读取标注文件（如果有）
            if label_path and os.path.exists(label_path):
                self._load_labels(label_path, width, height)
            
            # 转换为QPixmap并显示
            self._update_display(image)
            
        except Exception as e:
            print(f"预览失败: {str(e)}")
            import traceback
            traceback.print_exc()
            self.setText(f"预览失败: {str(e)}")
            self.current_image = None
            self.boxes = []
    
    def _load_labels(self, label_path, width, height):
        """加载标注文件"""
        print(f"正在读取标注文件: {label_path}")
        try:
            with open(label_path, 'r') as f:
                for line in f:
                    try:
                        values = line.strip().split()
                        if len(values) >= 5:
                            # YOLO格式：class_id, x_center, y_center, width, height
                            class_id = int(values[0])
                            x_center_rel = float(values[1])
                            y_center_rel = float(values[2])
                            w_rel = float(values[3])
                            h_rel = float(values[4])
                            
                            # 转换为像素坐标
                            x_center = int(x_center_rel * width)
                            y_center = int(y_center_rel * height)
                            w = int(w_rel * width)
                            h = int(h_rel * height)
                            
                            # 存储标注信息：(x, y, w, h, class_id)
                            self.boxes.append((
                                max(0, x_center - w//2),  # x
                                max(0, y_center - h//2),  # y
                                w,  # width
                                h,  # height
                                class_id  # class_id
                            ))
                            
                    except Exception as e:
                        print(f"警告：解析标注行时出错: {str(e)}, 行内容: {line}")
                        continue
                        
        except Exception as e:
            print(f"读取标注文件时出错: {str(e)}")
            raise
    
    def _update_display(self, image):
        """更新显示的图片"""
        height, width = image.shape[:2]
        bytes_per_line = 3 * width
        q_image = QImage(image.data, width, height, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(q_image)
        
        # 保持宽高比缩放
        scaled_pixmap = pixmap.scaled(
            self.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        
        self.setPixmap(scaled_pixmap)
        self.current_image = scaled_pixmap
        self.update()  # 触发重绘
    
    def paintEvent(self, event):
        """重写绘制事件，添加标注框"""
        super().paintEvent(event)
        
        if not (self.current_image and self.boxes and self.original_size):
            return
            
        try:
            painter = QPainter(self)
            
            # 计算缩放比例和偏移量
            orig_h, orig_w = self.original_size
            scaled_w = self.current_image.width()
            scaled_h = self.current_image.height()
            scale = min(scaled_w / orig_w, scaled_h / orig_h)
            x_offset = (self.width() - scaled_w) // 2
            y_offset = (self.height() - scaled_h) // 2
            
            # 绘制所有标注框
            for box in self.boxes:
                x, y, w, h, class_id = box
                
                # 获取颜色
                color = self.class_colors[class_id] if self.class_colors else (255, 0, 0)
                pen = QPen(QColor(*color))
                pen.setWidth(self.line_thickness)
                painter.setPen(pen)
                
                # 计算缩放后的坐标和尺寸
                box_x = int(x * scale) + x_offset
                box_y = int(y * scale) + y_offset
                box_w = int(w * scale)
                box_h = int(h * scale)
                
                # 绘制边框
                painter.drawRect(box_x, box_y, box_w, box_h)
                
                # 绘制标签
                if self.show_labels and self.class_names:
                    label = self.class_names[class_id]
                    painter.drawText(box_x, box_y - 5, label)
                    
        except Exception as e:
            print(f"绘制标注框时出错: {str(e)}")
            import traceback
            traceback.print_exc() 