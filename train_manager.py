import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PyQt5.QtCore import QObject, pyqtSignal
from ultralytics import YOLO
import importlib.util
import os
import sys
from ultralytics.data import build_dataloader, build_dataset
from optimization_manager import OptimizationManager
from data_aug_manager import DataAugManager

class TrainManager(QObject):
    # 定义信号
    model_changed = pyqtSignal(str)
    image_settings_changed = pyqtSignal(dict)
    optimization_settings_changed = pyqtSignal(dict)
    augmentation_settings_changed = pyqtSignal(dict)
    training_status_updated = pyqtSignal(dict)

    def __init__(self):
        super().__init__()
        self.model_config = {'model': 'YOLOv8'}  # 默认使用 YOLOv8
        self.image_settings = {}
        self.optimization_settings = {}
        self.augmentation_settings = {}
        self.training_settings = {}
        self.training_status = {'epoch': 0, 'loss': [], 'accuracy': []}
        self.model = None
        self.optimizer = None
        self.criterion = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.custom_model_class = None
        self.custom_model_params = {}
        self.optimization_manager = OptimizationManager()
        self.total_images = self._get_total_images()  # 使用下划线前缀表示这是一个内部方法
        self.data_aug_manager = DataAugManager()

    def _get_total_images(self):
        try:
            # 假设数据集配置文件位于 'dataset/data.yaml'
            data_yaml_path = os.path.join('dataset', 'data.yaml')
            if os.path.exists(data_yaml_path):
                dataset = build_dataset(data_yaml_path)
                return len(dataset)
            else:
                print("Dataset not found. Using default value.")
                return 1000  # 默认值
        except Exception as e:
            print(f"Error getting total images from dataset: {e}")
            return 1000  # 默认值

    def update_model_config(self, model_name, backbone):
        self.model_config['model'] = model_name
        self.model_config['backbone'] = backbone
        self.model_changed.emit(model_name)

    def update_image_settings(self, width, height, channels, aspect_ratio_locked):
        self.image_settings = {
            'width': width,
            'height': height,
            'channels': channels,
            'aspect_ratio_locked': aspect_ratio_locked
        }
        self.image_settings_changed.emit(self.image_settings)

    def update_optimization_settings(self, settings):
        try:
            batch_size = int(settings.get('batch_size', 0))
            iterations = int(settings.get('iterations', 0))
            epochs = int(settings.get('epochs', 0))
            learning_rate = float(settings.get('learning_rate', 0.0))
            optimizer = settings.get('optimizer', '')
            lr_schedule = settings.get('lr_schedule', '')

            if batch_size < 0 or iterations < 0 or epochs < 0 or learning_rate < 0:
                return  # 不做任何操作，等待有效输入

            if batch_size == 0 and iterations == 0:
                return  # 不做任何操作，等待有效输入

            if batch_size == 0 and iterations != 0:
                batch_size = max(1, self.total_images // iterations)
            elif iterations == 0 and batch_size != 0:
                iterations = max(1, self.total_images // batch_size)
            
            self.optimization_manager.update_settings(
                batch_size=batch_size,
                iterations=iterations,
                epochs=epochs,
                learning_rate=learning_rate,
                optimizer_type=optimizer,
                lr_schedule_type=lr_schedule
            )
            self.optimization_settings_changed.emit(self.optimization_manager.settings)
        except ValueError:
            # 输入不是有效的数字，不做任何操作
            pass
        except Exception as e:
            print(f"Error updating optimization settings: {e}")

    def update_augmentation_settings(self, settings):
        self.data_aug_manager.update_settings('enabled', settings['enabled'])
        for option in ['random_flip', 'random_brightness', 'random_contrast', 'random_saturation', 'mirror', 'random_rotation']:
            self.data_aug_manager.update_settings(option, settings[option])

    def update_training_settings(self, device):
        self.training_settings['device'] = device

    def import_custom_model(self, model_dir):
        try:
            # 检查目录结构是否符合 YOLOv8 的标准
            if not os.path.isfile(os.path.join(model_dir, 'models', 'yolo.py')):
                raise ImportError("The directory structure does not match YOLOv8 standard.")

            # 将模型目录添加到 Python 路径
            sys.path.insert(0, model_dir)
            
            # 尝试导入自定义 YOLO 模型
            try:
                from models.yolo import YOLO as CustomYOLO
            except ImportError:
                raise ImportError("Could not import custom YOLO model.")
            
            # 验证模型
            try:
                dummy_model = CustomYOLO('yolov8n.yaml')  # 使用默认配置创建模型实例
                print(f"Custom YOLO model structure: {dummy_model}")
            except Exception as e:
                raise ValueError(f"Error validating model: {str(e)}")
            
            self.custom_model_class = CustomYOLO
            print(f"Custom YOLO model imported from {model_dir}")
            return True, f"Custom YOLO model successfully imported and validated from {model_dir}"
        except Exception as e:
            print(f"Error importing or validating custom model: {str(e)}")
            return False, f"Error importing or validating custom model: {str(e)}"
        finally:
            # 从 Python 路径中移除模型目录
            if model_dir in sys.path:
                sys.path.remove(model_dir)

    def create_model(self):
        if self.model_config['model'] == 'YOLOv8':
            model_path = os.path.join('ultralytics', 'cfg', 'models', 'v8', 'yolov8n.yaml')
            self.model = YOLO(model_path)
        elif self.model_config['model'] == 'CustomYOLO':
            if self.custom_model_class:
                model_path = os.path.join(self.custom_model_dir, 'models', 'yolov8n.yaml')
                self.model = self.custom_model_class(model_path)
                print("Custom YOLO model created")
            else:
                raise ValueError("Custom YOLO model not imported")
        else:
            raise ValueError("Unsupported model")

    def create_optimizer(self):
        self.optimization_manager.create_optimizer(self.model.parameters())
        self.optimization_manager.create_lr_scheduler()

    def create_criterion(self):
        # 这里使用二元交叉熵损失作为示例
        self.criterion = nn.BCEWithLogitsLoss()

    def start_training(self):
        self.create_model()
        self.create_optimizer()
        self.create_criterion()
        
        # 检查图像设置是否完整
        if not all(key in self.image_settings for key in ['width', 'height', 'channels']):
            raise ValueError("Image settings are incomplete. Please set width, height, and channels.")
        
        if isinstance(self.model, YOLO):
            self.train_yolo()
        else:
            self.train_custom_model()

    def train_yolo(self):
        epochs = self.optimization_manager.get_epochs()
        batch_size = self.optimization_manager.get_batch_size()
        
        # 设置练参数
        data_yaml_path = os.path.join('dataset', 'data.yaml')
        
        try:
            # 创建自定义数据加载器
            train_loader, _ = build_dataloader(data_yaml_path, batch_size=batch_size, img_size=640, augment=True)
        except Exception as e:
            print(f"Error loading dataset: {e}. Using mock data.")
            train_loader = self.create_mock_dataloader(batch_size)
        
        # 自定义训练循环
        for epoch in range(epochs):
            for batch_idx, batch in enumerate(train_loader):
                images, targets = batch['img'], batch['cls']
                
                # 应用数据增强
                images = torch.stack([self.apply_augmentations(img) for img in images])
                
                # 前向传播
                loss, _ = self.model(images, targets)
                
                # 反向传播和优化
                loss.backward()
                self.optimizer.step()
                self.optimizer.zero_grad()
                
                # 应用 warmup
                self.optimization_manager.apply_warmup(epoch * len(train_loader) + batch_idx)
                
                # 更新训练状态
                self.training_status['epoch'] = epoch + 1
                self.training_status['loss'].append(loss.item())
                self.training_status_updated.emit(self.training_status)
            
            # 更新学习率
            self.optimization_manager.step_scheduler()
            
            # 更新训练状态
            current_lr = self.optimization_manager.get_current_lr()
            self.training_status['learning_rate'] = current_lr
            self.training_status_updated.emit(self.training_status)
        
        # 训练完成后保存模型
        self.model.save('trained_model.pt')

    def train_custom_model(self):
        # 实现自定义模型的训练逻辑
        print("Training custom model...")
        
        # 设置训练参数
        epochs = self.optimization_settings.get('epochs', 100)
        batch_size = self.optimization_settings.get('batch_size', 16)
        
        # 创建数据加载器（这里需要根据你的数据集实现）
        train_loader = self.create_custom_dataloader()
        
        for epoch in range(epochs):
            for batch in train_loader:
                images, targets = batch
                
                # 应用图像设置
                images = torch.stack([self.apply_image_settings(img) for img in images])
                
                # 前向传播
                outputs = self.model(images)
                loss = self.criterion(outputs, targets)
                
                # 反向传播和优化
                loss.backward()
                self.optimizer.step()
                self.optimizer.zero_grad()
                
                # 更新训练状态
                self.training_status['epoch'] = epoch + 1
                self.training_status['loss'].append(loss.item())
                self.training_status_updated.emit(self.training_status)
        
        # 训练完成后保存模型
        torch.save(self.model.state_dict(), 'custom_trained_model.pt')

    def stop_training(self):
        # 实现停止训练的逻辑
        print("Training stopped.")

    def resume_training(self):
        # 实现恢复训练的逻辑
        print("Training resumed.")

    def plot_training_progress(self):
        # 使用matplotlib创建训练进度图
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 10))
        
        epochs = range(1, len(self.training_status['loss']) + 1)
        
        ax1.plot(epochs, self.training_status['loss'], 'bo-')
        ax1.set_title('Training Loss')
        ax1.set_xlabel('Epochs')
        ax1.set_ylabel('Loss')

        ax2.plot(epochs, self.training_status['accuracy'], 'ro-')
        ax2.set_title('Training Accuracy')
        ax2.set_xlabel('Epochs')
        ax2.set_ylabel('Accuracy')

        plt.tight_layout()
        return fig

    def update_custom_model_params(self, **kwargs):
        self.custom_model_params = kwargs

    def apply_image_settings(self, image):
        # 应用图像尺寸调整
        if self.image_settings.get('width') and self.image_settings.get('height'):
            image = torch.nn.functional.interpolate(
                image.unsqueeze(0), 
                size=(self.image_settings['height'], self.image_settings['width']),
                mode='bilinear', 
                align_corners=False
            ).squeeze(0)
        
        # 应用通道数调整
        if self.image_settings.get('channels'):
            if self.image_settings['channels'] == 1:
                image = image.mean(dim=0, keepdim=True)  # 转换为灰度图
            elif self.image_settings['channels'] == 3:
                if image.shape[0] == 1:
                    image = image.repeat(3, 1, 1)  # 灰度图转RGB
        
        return image

    def create_mock_dataloader(self, batch_size):
        class MockDataset(torch.utils.data.Dataset):
            def __init__(self, num_samples=1000):
                self.num_samples = num_samples

            def __len__(self):
                return self.num_samples

            def __getitem__(self, idx):
                # 创建模拟图像和标签
                image = torch.rand(3, 640, 640)
                target = torch.rand(10, 5)  # 假设每个图像最多10个目标，每个目标5个值（类别+边界框）
                return {'img': image, 'cls': target}

        dataset = MockDataset(self.total_images)
        return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    def apply_augmentations(self, image):
        settings = self.data_aug_manager.get_settings()
        if not settings['enabled']:
            return image

        # 应用各种数据增强
        if settings['random_flip']:
            # 实现随机水平翻转
            pass
        if settings['random_brightness']:
            # 实现随机亮度调整
            pass
        if settings['random_contrast']:
            # 实现随机对比度调整
            pass
        if settings['random_saturation']:
            # 实现随机饱和度调整
            pass
        if settings['mirror']:
            # 实现镜像
            pass
        if settings['random_rotation']:
            # 实现随机旋转
            pass

        return image






