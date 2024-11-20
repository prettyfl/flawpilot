from PyQt5.QtWidgets import QWidget, QVBoxLayout, QLabel
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPainter, QPen, QColor, QPixmap
import cv2
import os

class LabelVisualizerWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        
        # 创建布局
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(0, 0, 0, 0)  # 移除边距
        
        # 创建用于显示图片的QLabel
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(400, 300)  # 设置最小尺寸
        self.layout.addWidget(self.image_label)
        
        # 初始化其他变量
        self.boxes = []
        self.current_image = None
        self.original_size = None
        self.class_names = None
        self.class_colors = None
        self.show_labels = True
        self.line_thickness = 2
        self.font_scale = 0.5
        
    def set_image(self, image_path, label_path=None):
        """设置要显示的图片和标注"""
        try:
            # 读取图片
            self.current_image = cv2.imread(image_path)
            if self.current_image is None:
                raise Exception("无法读取图片")
            
            # 转换为RGB
            self.current_image = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2RGB)
            self.original_size = self.current_image.shape[:2]
            
            # 清空已有的框
            self.boxes = []
            
            # 如果有标注文件，读取标注
            if label_path and os.path.exists(label_path):
                with open(label_path, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            # YOLO格式：class_id x_center y_center width height
                            class_id = int(parts[0])
                            x_center = float(parts[1])
                            y_center = float(parts[2])
                            width = float(parts[3])
                            height = float(parts[4])
                            
                            # 转换为像素坐标
                            img_h, img_w = self.original_size
                            x = int((x_center - width/2) * img_w)
                            y = int((y_center - height/2) * img_h)
                            w = int(width * img_w)
                            h = int(height * img_h)
                            
                            self.boxes.append((class_id, x, y, w, h))
            
            # 生成随机颜色（如果需要）
            if not self.class_colors:
                num_classes = max([box[0] for box in self.boxes]) + 1 if self.boxes else 0
                self.class_colors = [self.generate_color(i) for i in range(max(num_classes, 1))]
            
            self.update_display()
            
        except Exception as e:
            print(f"Error setting image: {str(e)}")
            import traceback
            traceback.print_exc()
    
    def update_display(self):
        """更新显示"""
        if self.current_image is None:
            return
            
        # 创建副本用于绘制
        display_image = self.current_image.copy()
        
        # 绘制标注框
        if self.boxes:
            for class_id, x, y, w, h in self.boxes:
                color = self.class_colors[class_id]
                rgb_color = (color.red(), color.green(), color.blue())
                cv2.rectangle(display_image, 
                            (x, y), 
                            (x + w, y + h), 
                            rgb_color, 
                            self.line_thickness)
                
                if self.show_labels:
                    label = f"Class {class_id}"
                    cv2.putText(display_image, 
                              label, 
                              (x, y - 5),
                              cv2.FONT_HERSHEY_SIMPLEX,
                              self.font_scale,
                              rgb_color,
                              self.line_thickness)
        
        # 转换为QImage
        height, width, channel = display_image.shape
        bytes_per_line = 3 * width
        q_image = QImage(display_image.data,
                        width,
                        height,
                        bytes_per_line,
                        QImage.Format_RGB888)
        
        # 获取当前可用空间
        available_width = self.image_label.width()
        available_height = self.image_label.height()
        
        # 计算缩放比例
        scale_w = available_width / width
        scale_h = available_height / height
        scale = min(scale_w, scale_h)
        
        # 缩放图片
        scaled_pixmap = QPixmap.fromImage(q_image).scaled(
            int(width * scale),
            int(height * scale),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        
        # 显示图片
        self.image_label.setPixmap(scaled_pixmap)
    
    def resizeEvent(self, event):
        """窗口大小改变时重绘"""
        super().resizeEvent(event)
        self.update_display()
    
    def generate_color(self, index):
        """生成类别颜色"""
        colors = [
            QColor(255, 0, 0),    # 红
            QColor(0, 255, 0),    # 绿
            QColor(0, 0, 255),    # 蓝
            QColor(255, 255, 0),  # 黄
            QColor(255, 0, 255),  # 紫
            QColor(0, 255, 255),  # 青
        ]
        return colors[index % len(colors)]