from PyQt5.QtWidgets import QWidget, QVBoxLayout, QLabel, QSlider
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPainter, QPen, QColor, QPixmap
import cv2
import os
import random
import yaml

class LabelVisualizerWidget(QWidget):
    def __init__(self, parent=None, yaml_path=None):
        super().__init__(parent)
        
        # 创建布局
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(0, 0, 0, 0)
        
        # 创建用于显示图片的QLabel
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(400, 300)
        self.layout.addWidget(self.image_label)
        
        # 初始化变量
        self.boxes = []
        self.current_image = None
        self.original_size = None
        self.class_names = None
        self.class_colors = None
        self.show_labels = True
        self.line_thickness = 2
        self.font_scale = 0.5
        self.show_confidence = False
        self.confidences = []
        
        # 如果提供了YAML路径，加载类别名称
        if yaml_path:
            self.load_yaml_config(yaml_path)
    
    def load_yaml_config(self, yaml_path):
        """从YAML文件加载配置"""
        try:
            with open(yaml_path, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f)
                if 'names' in data:
                    self.set_class_names(data['names'])
                    return True
        except Exception as e:
            print(f"Warning: Could not load class names from YAML: {str(e)}")
            return False
    
    def set_image(self, image_path, label_path=None, confidences=None):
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
            self.confidences = confidences if confidences else []
            
            # 如果有标注文件，读取标注
            if label_path and os.path.exists(label_path):
                with open(label_path, 'r') as f:
                    class_ids = set()  # 用于收集所有出现的类别ID
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            # 在循环内部定义变量，确保每次迭代都有新的值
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
                            class_ids.add(class_id)
                            
                            # 只在成功读取数据后打印
                            print(f"读取标注: class_id={class_id}, 坐标=({x},{y},{w},{h})")
                            if self.class_names:
                                print(f"对应类别名称: {self.class_names[class_id] if class_id < len(self.class_names) else 'unknown'}")
                
                    # 确保有足够的颜色
                    if class_ids and (not self.class_colors or len(self.class_colors) <= max(class_ids)):
                        self.generate_colors(max(class_ids) + 1)
                
            self.update_display()
            
        except Exception as e:
            print(f"Error setting image: {str(e)}")
            import traceback
            traceback.print_exc()
    
    def generate_colors(self, num_classes):
        """根据类别数量生成随机颜色"""
        random.seed(42)  # 固定随机种子，确保颜色一致性
        
        self.class_colors = []
        for i in range(num_classes):
            # 生成HSV颜色空间的颜色，确保颜色饱和度和亮度适中
            hue = i / num_classes
            color = QColor.fromHsvF(hue, 0.8, 0.9)
            self.class_colors.append(color)
    
    def set_class_names(self, names):
        """设置类别名称列表"""
        self.class_names = names
        # 根据类别数量生成颜色
        self.generate_colors(len(names))
    
    def update_display(self):
        """更新显示"""
        if self.current_image is None:
            return
            
        # 创建副本用于绘制
        display_image = self.current_image.copy()
        
        # 绘制标注框
        if self.boxes and self.class_colors:
            for i, (class_id, x, y, w, h) in enumerate(self.boxes):
                if class_id < len(self.class_colors):
                    color = self.class_colors[class_id]
                    rgb_color = (color.red(), color.green(), color.blue())
                    
                    # 绘制矩形
                    cv2.rectangle(display_image, 
                                (x, y), 
                                (x + w, y + h), 
                                rgb_color, 
                                self.line_thickness)
                    
                    # 绘制标签
                    if self.show_labels:
                        if self.class_names and class_id < len(self.class_names):
                            label = self.class_names[class_id]
                        else:
                            label = f"Class {class_id}"
                            
                        # 只在显示置信度且有置信度值时添加置信度信息
                        if self.show_confidence and i < len(self.confidences):
                            label = f"{label} {self.confidences[i]:.2f}"
                        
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
    
    def clear(self):
        """清除预览区域的内容"""
        if hasattr(self, 'scene'):
            self.scene.clear()
        # 如果有其他需要清理的内容，在这里添加
    
    def on_zoom_changed(self, value):
        if hasattr(self, 'current_image'):
            scale = value / 100.0
            scaled_image = self.current_image.scaled(
                self.current_image.width() * scale,
                self.current_image.height() * scale,
                Qt.KeepAspectRatio
            )
            self.image_label.setPixmap(scaled_image)
    
   