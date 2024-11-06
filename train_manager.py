#############################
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
from ultralytics.data import build_dataloader
from ultralytics.data.dataset import YOLODataset
from optimization_manager import OptimizationManager
from data_aug_manager import DataAugManager
from image_augmentation import ImageAugmentation
import json
import paramiko
import time
from utils.sync_manager import SyncManager
from utils.log_manager import TrainingLogger

class TrainManager(QObject):
    # 定义信号
    model_changed = pyqtSignal(str)
    image_settings_changed = pyqtSignal(dict)
    optimization_settings_changed = pyqtSignal(dict)
    augmentation_settings_changed = pyqtSignal(dict)
    training_status_updated = pyqtSignal(dict)
    # 添加新的信号
    training_started = pyqtSignal()
    training_paused = pyqtSignal()
    training_stopped = pyqtSignal()
    training_resumed = pyqtSignal()
    training_completed = pyqtSignal()
    training_error = pyqtSignal(str)
    time_updated = pyqtSignal(dict)  # 新增时间信号
    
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
        self.is_training = False
        self.is_paused = False
        self.current_epoch = 0
        self.start_time = None
        self.pause_time = None
        self.total_pause_time = 0
        self.last_update_time = None
        self.epoch_times = []  # 用于存储每个epoch的耗时
        self._dataset_info = None  # 使用私有属性存储数据集信息

    @property
    def dataset_info(self):
        """获取数据集信息"""
        return self._dataset_info

    @dataset_info.setter
    def dataset_info(self, value):
        """设置数据集信息"""
        print(f"设置 TrainManager 数据集信息: {value}")
        self._dataset_info = value

    def set_dataset_info(self, dataset_info):
        """设置数据集信息的方法"""
        print(f"通过方法设置 TrainManager 数据集信息: {dataset_info}")
        self._dataset_info = dataset_info

    def _get_total_images(self):
        try:
            # 假设数据集配置文件位于 'dataset/data.yaml'
            data_yaml_path = os.path.join('dataset', 'data.yaml')
            if os.path.exists(data_yaml_path):
                dataset = YOLODataset(data_yaml_path, task='detect')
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
            # 只有当所有必需的值都存在且有效时才更新设置
            batch_size = settings.get('batch_size', '')
            iterations = settings.get('iterations', '')
            epochs = settings.get('epochs', '')
            learning_rate = settings.get('learning_rate', '')
            optimizer = settings.get('optimizer', '')
            lr_schedule = settings.get('lr_schedule', '')

            # 如果任何必需的值为空，直接返回
            if not all([batch_size, epochs, learning_rate, optimizer]):
                return

            # 转换为适当的类型
            batch_size = int(batch_size)
            iterations = int(iterations) if iterations else 0
            epochs = int(epochs)
            learning_rate = float(learning_rate)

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

        # Handle invalid combinations
        if settings['random_flip'] and settings['mirror']:
            print("Invalid combination: 'random_flip' and 'mirror'. Disabling 'mirror'.")
            self.data_aug_manager.update_settings('mirror', False)

        # Display performance tips
        tips = self.data_aug_manager.get_performance_tips()
        for tip in tips:
            print(f"Performance Tip: {tip}")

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
        if self.is_training and not self.is_paused:
            # 如果正在训练，则暂停
            self.pause_training()
            return
            
        try:
            if not self.is_paused:
                # 新训练开始
                self.create_model()
                self.create_optimizer()
                self.create_criterion()
                self.current_epoch = 0
            
            self.is_training = True
            self.is_paused = False
            
            if isinstance(self.model, YOLO):
                self.train_yolo()
            else:
                self.train_custom_model()
                
            self.training_started.emit()
            
        except Exception as e:
            self.is_training = False
            self.training_error.emit(str(e))

    def pause_training(self):
        try:
            # 保存检查点
            checkpoint = {
                'epoch': self.current_epoch,
                'model_state': self.model.state_dict(),
                'optimizer_state': self.optimizer.state_dict() if self.optimizer else None,
                'training_status': self.training_status,
                'is_paused': True
            }
            
            # 创建检查点目录（如果不存在）
            checkpoint_dir = os.path.join(os.getcwd(), 'checkpoints')
            os.makedirs(checkpoint_dir, exist_ok=True)
            
            # 保存检查点文件
            checkpoint_path = os.path.join(checkpoint_dir, f'checkpoint_pause_{time.strftime("%Y%m%d_%H%M%S")}.pt')
            torch.save(checkpoint, checkpoint_path)
            print(f"Checkpoint saved to {checkpoint_path}")
            
            self.is_paused = True
            self.training_paused.emit()
            
        except Exception as e:
            print(f"Error saving checkpoint: {str(e)}")
            self.training_error.emit(f"保存检查点失败: {str(e)}")

    def stop_training(self):
        self.is_training = False
        self.is_paused = False
        self.current_epoch = 0
        self.training_stopped.emit()
        
    def resume_training(self):
        try:
            # 查找最新的检查点
            checkpoint_dir = os.path.join(os.getcwd(), 'checkpoints')
            if os.path.exists(checkpoint_dir):
                checkpoint_files = [f for f in os.listdir(checkpoint_dir) if f.startswith('checkpoint_pause_')]
                if checkpoint_files:
                    # 获取最新的检查点文件
                    latest_checkpoint = max(checkpoint_files, key=lambda x: os.path.getctime(os.path.join(checkpoint_dir, x)))
                    checkpoint_path = os.path.join(checkpoint_dir, latest_checkpoint)
                    
                    # 加载检查点
                    checkpoint = torch.load(checkpoint_path)
                    
                    # 恢复模型和优化器状态
                    self.model.load_state_dict(checkpoint['model_state'])
                    if checkpoint['optimizer_state'] and self.optimizer:
                        self.optimizer.load_state_dict(checkpoint['optimizer_state'])
                    
                    # 恢复训练状态
                    self.current_epoch = checkpoint['epoch']
                    self.training_status = checkpoint['training_status']
                    
                    print(f"Resumed from checkpoint: {checkpoint_path}")
            
            self.is_paused = False
            self.training_resumed.emit()
            self.start_training()  # 继续训练
            
        except Exception as e:
            print(f"Error loading checkpoint: {str(e)}")
            self.training_error.emit(f"加载检查点失败: {str(e)}")

    def train_yolo(self):
        try:
            epochs = self.optimization_manager.get_epochs()
            batch_size = self.optimization_manager.get_batch_size()
            
            # 设置训练参数
            data_yaml_path = os.path.join('dataset', 'data.yaml')
            
            try:
                train_loader, _ = build_dataloader(data_yaml_path, batch_size=batch_size, img_size=640, augment=True)
            except Exception as e:
                print(f"Error loading dataset: {e}. Using mock data.")
                train_loader = self.create_mock_dataloader(batch_size)
            
            # 从上次暂停的地方继续
            for epoch in range(self.current_epoch, epochs):
                if not self.is_training:
                    break
                    
                if self.is_paused:
                    # 保存当前状态的检查点
                    self.pause_training()
                    self.current_epoch = epoch
                    return
            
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
            
            if self.is_training:  # 如果是正常完成而不是被中断
                self.training_completed.emit()
                
        except Exception as e:
            self.training_error.emit(str(e))
            raise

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

        # Apply augmentations in the optimized order
        for operation in settings.get('augmentation_order', []):
            if settings[operation]:
                image = self.apply_single_augmentation(image, operation)

        return image

    def apply_single_augmentation(self, image, operation):
        # Example implementation of applying a single augmentation
        if operation == 'random_flip':
            # Apply random flip
            pass
        elif operation == 'random_brightness':
            # Apply random brightness
            pass
        # Add other operations as needed
        return image

    def train_on_cloud(self):
        max_retries = 3
        retry_delay = 5  # seconds
        retry_count = 0
        
        while retry_count < max_retries:
            try:
                if not self.ssh_client or not self.ssh_client.get_transport().is_active():
                    self._reconnect_ssh()
            
                # 创建同步管理器
                sftp = self.ssh_client.open_sftp()
                sync_manager = SyncManager(
                local_dir='./training',
                remote_dir='~/autodl-tmp/training',
                sftp=sftp
                )
            
                # 创建日志管理器
                self.logger = TrainingLogger()
                
                # 开始文件监控
                sync_manager.start_monitoring()
                
                try:
                    # 准备训练配置
                    training_config = self._prepare_training_config()
                    
                    # 同步初始文件
                    self._sync_initial_files(sync_manager)
                    
                    # 检查是否有之前的检查点
                    checkpoint = self._check_remote_checkpoint()
                    if checkpoint:
                        self._restore_from_checkpoint(checkpoint)
                    
                    # 开始训练
                    self._execute_cloud_training()
                
                finally:
                    sync_manager.stop_monitoring()
                    sftp.close()
            
                break  # 训练成功完成，退出重试循环
            
            except paramiko.SSHException as e:
                retry_count += 1
                self.logger.log_error(f"SSH connection error (attempt {retry_count}/{max_retries})", e)
                
                if retry_count < max_retries:
                    time.sleep(retry_delay)
                    continue
                raise
            
            except Exception as e:
                self.logger.log_error("Unexpected error during cloud training", e)
            raise

    def _reconnect_ssh(self):
        """重新建立SSH连接"""
        if self.ssh_client:
            self.ssh_client.close()
        
        ssh_cmd, password = self.ssh_credentials_manager.load_credentials()
        if not ssh_cmd or not password:
            raise ValueError("No saved SSH credentials available")
            
        username, hostname = ssh_cmd.split('@')
        self.ssh_client = paramiko.SSHClient()
        self.ssh_client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        self.ssh_client.connect(
            hostname=hostname,
            username=username,
            password=password,
            timeout=10
        )

    def _prepare_training_config(self):
        """准备训练配置"""
        return {
            'batch_size': self.optimization_manager.get_batch_size(),
            'epochs': self.optimization_manager.get_epochs(),
            'learning_rate': self.optimization_manager.get_learning_rate(),
            'optimizer': self.optimization_manager.get_optimizer_type(),
            'lr_schedule': self.optimization_manager.get_lr_schedule_type(),
            'augmentation': self.data_aug_manager.get_settings(),
            'device': "cuda" if self.training_settings['device'] == "云端GPU" else "cpu"
        }

    def _sync_initial_files(self, sync_manager):
        """同步初始训练文件"""
        essential_files = [
            'model.py',
            'data.yaml',
            'training_config.json',
            # 添加其他必要文件
        ]
        
        for file in essential_files:
            if os.path.exists(file):
                sync_manager.queue_sync(file)
        
        sync_manager.sync_files()

    def _check_remote_checkpoint(self):
        """检查远程检查点"""
        try:
            stdin, stdout, stderr = self.ssh_client.exec_command(
                'ls -t ~/autodl-tmp/training/logs/*/checkpoint_*.pt 2>/dev/null | head -n 1'
            )
            checkpoint_path = stdout.read().decode().strip()
            
            if checkpoint_path:
                # 下载检查点
                local_path = os.path.join(self.logger.session_dir, 'remote_checkpoint.pt')
                sftp = self.ssh_client.open_sftp()
                sftp.get(checkpoint_path, local_path)
                sftp.close()
                return torch.load(local_path)
                
        except Exception as e:
            self.logger.log_error("Error checking remote checkpoint", e)
        
        return None

    def _restore_from_checkpoint(self, checkpoint):
        """从检查点恢复训练状态"""
        self.model.load_state_dict(checkpoint['model_state'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state'])
        self.current_epoch = checkpoint['epoch']
        self.training_status = checkpoint.get('training_status', {})

    def _execute_cloud_training(self):
        try:
            # 添加训练控制信号处理
            control_file = os.path.join('~/autodl-tmp/training', 'control.json')
            
            if self.is_paused:
                # 向云端发送暂停信号
                control = {'action': 'pause'}
                self.ssh_client.exec_command(f'echo \'{json.dumps(control)}\' > {control_file}')
                return
                
            command = (
                f"cd ~/autodl-tmp/training && "
                f"python train.py "
                f"--config training_config.json "
                f"--resume {self.current_epoch if self.current_epoch else 0} "
                f"--control-file {control_file}"  # 添加控制文件参数
            )
            
            stdin, stdout, stderr = self.ssh_client.exec_command(command)
        
            while True:
                line = stdout.readline()
                if not line:
                    break
                
            # 解析训练输出
                try:
                    training_info = self.parse_training_output(line)
                    if training_info:
                        # 更新训练状态
                        self.training_status.update(training_info)
                        self.training_status_updated.emit(self.training_status)
                        
                        # 记录到日志
                        self.logger.log_training_state(
                            training_info.get('epoch', 0),
                            training_info
                        )
                        
                        # 定期保存检查点
                        if training_info.get('epoch', 0) % 5 == 0:  # 每5个epoch保存一次
                            self.logger.save_checkpoint(
                                self.model.state_dict(),
                                self.optimizer.state_dict()
                            )
                except Exception as e:
                    self.logger.log_error("Error parsing training output", e)
                
        except Exception as e:
            self.logger.log_error("Error during cloud training execution", e)
            raise

    def save_checkpoint(self, is_cloud=False):
        try:
            checkpoint = {
                'epoch': self.current_epoch,
                'model_state': self.model.state_dict(),
                'optimizer_state': self.optimizer.state_dict() if self.optimizer else None,
                'training_status': self.training_status,
                'is_paused': True
            }
            
            if is_cloud:
                # 云端检查点保存
                checkpoint_path = '~/autodl-tmp/training/checkpoints/checkpoint_pause.pt'
                save_command = f"torch.save(checkpoint, '{checkpoint_path}')"
                self.ssh_client.exec_command(f"python -c '{save_command}'")
            else:
                # 本地检查点保存
                checkpoint_dir = os.path.join(os.getcwd(), 'checkpoints')
                os.makedirs(checkpoint_dir, exist_ok=True)
                checkpoint_path = os.path.join(checkpoint_dir, 
                    f'checkpoint_pause_{time.strftime("%Y%m%d_%H%M%S")}.pt')
                torch.save(checkpoint, checkpoint_path)
                
            print(f"Checkpoint saved to {checkpoint_path}")
            return checkpoint_path
            
        except Exception as e:
            print(f"Error saving checkpoint: {str(e)}")
            raise

    def _update_training_time(self):
        if not self.start_time:
            return
            
        current_time = time.time()
        elapsed_time = current_time - self.start_time - self.total_pause_time
        
        if self.epoch_times and self.current_epoch > 0:
            avg_epoch_time = sum(self.epoch_times) / len(self.epoch_times)
            remaining_epochs = self.optimization_settings.get('epochs', 100) - self.current_epoch
            estimated_remaining_time = avg_epoch_time * remaining_epochs
        else:
            estimated_remaining_time = None
            
        time_info = {
            'elapsed_time': elapsed_time,
            'estimated_remaining_time': estimated_remaining_time,
            'current_epoch': self.current_epoch,
            'total_epochs': self.optimization_settings.get('epochs', 100)
        }
        
        self.time_updated.emit(time_info)




