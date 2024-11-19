# 训练管理器
from PyQt5.QtCore import QObject, pyqtSignal, QThread
import torch
import os
import yaml
import time
from train_manager import TrainManager
from ultralytics import YOLO
import math
from PyQt5 import QtWidgets

class TrainingThread(QThread):
    progress_signal = pyqtSignal(dict)
    error_signal = pyqtSignal(str)
    completed_signal = pyqtSignal()

    def __init__(self, training_func, training_args):
        super().__init__()
        self.training_func = training_func
        self.training_args = training_args

    def run(self):
        try:
            self.training_func(**self.training_args)
            self.completed_signal.emit()
        except Exception as e:
            self.error_signal.emit(str(e))

class TrainingManager(QObject):
    # 确保在类定义的最开始定义所有信号
    metrics_updated = pyqtSignal(dict)
    training_started = pyqtSignal()
    training_stopped = pyqtSignal()
    training_resumed = pyqtSignal()
    training_completed = pyqtSignal()
    training_error = pyqtSignal(str)
    training_progress_updated = pyqtSignal(dict)
    training_time_updated = pyqtSignal(dict)
    device_not_available = pyqtSignal(str)
    training_status_updated = pyqtSignal(dict)

    def __init__(self, train_manager=None, parent=None):
        super().__init__(parent)
        if train_manager is None:
            raise ValueError("train_manager cannot be None")
        self.train_manager = train_manager
        self._signals_connected = False
        self._dataset_info = None
        self.is_training = False
        self.is_paused = False
        self.training_params = {}
        self.training_thread = None

        # 只在一个地方设置信号连接
        self._setup_signals()

        # 测试信号是否正确定义
        print("\nTesting signal emission:")
        try:
            self.training_status_updated.emit({'test': 'test'})
            print("Status signal working")
        except Exception as e:
            print(f"Status signal error: {e}")
        
        try:
            self.training_time_updated.emit({'test': 'test'})
            print("Time signal working")
        except Exception as e:
            print(f"Time signal error: {e}")

        # 添加指标存储
        self.training_metrics = {
            'epochs': [],
            'train_loss_values': [],
            'val_loss_values': [],
            'map50_values': []
        }

    @property
    def dataset_info(self):
        """获取数据集信息"""
        return self._dataset_info

    @dataset_info.setter
    def dataset_info(self, value):
        """设置数据集信息"""
        print(f"设置 TrainingManager 数据集信息: {value}")
        self._dataset_info = value

    def set_dataset_info(self, dataset_info):
        """设置数据集信息的方法"""
        print(f"通过方法设置 TrainingManager 数据集信息: {dataset_info}")
        self._dataset_info = dataset_info

    def start_training(self):
        # 完整的训练状态检查
        if self.is_training or (hasattr(self, '_training_started') and self._training_started):
            print("Training already in progress")
            return False
        
        try:
            print("Starting training process...")
            self._training_started = True
            self.is_training = True
            self.is_paused = False
            
            if self.training_thread and self.training_thread.isRunning():
                print("Previous training thread still running")
                return False
            
            # 确保有数据集信息
            if not self.dataset_info:
                raise ValueError("Dataset information not available")
                
            # 获取模型类型
            model_type = self.training_params.get('model', '')
            print(f"Selected model type: {model_type}")
            
            if model_type == 'YOLOv8':
                # 创建并存储YOLO模型
                self.train_manager.yolo_model = YOLO('yolov8n.yaml')
                print("YOLO model created and stored")
                
            # 创建训练线程
            if model_type == 'YOLOv8':
                self.training_thread = TrainingThread(self.train_yolo, {})
            else:
                self.training_thread = TrainingThread(self.train_manager.start_training, {})
            
            # 连接线程信号
            self.training_thread.error_signal.connect(self._handle_training_error)
            self.training_thread.completed_signal.connect(self._handle_training_completed)
            
            # 启动训练线程
            self.training_thread.start()
            self.training_started.emit()
            return True
            
        except Exception as e:
            self.is_training = False
            self._training_started = False
            error_msg = f"Training failed to start: {str(e)}"
            print(error_msg)
            self.training_error.emit(error_msg)
            return False

    def _handle_training_error(self, error_msg):
        """处理训练线程中的错误"""
        self.is_training = False
        self.training_error.emit(error_msg)

    def _handle_training_completed(self):
        """处理训练完成"""
        self.is_training = False
        self._training_started = False  # 重置训练状态
        self.training_completed.emit()

    def train_yolo(self):
        try:
            # 确保清理之前的训练线程
            if hasattr(self, 'model') and self.model is not None:
                del self.model
            
            # 重置训练状态
            self.current_epoch = 0
            self.training_metrics = {
                'epochs': [],
                'train_loss_values': [],
                'val_loss_values': [],
                'map50_values': []
            }

            # 初始化时间相关变量
            self.start_time = time.time()
            self.epoch_times = []
            self.total_epochs = self.training_params.get('epochs', 100)
            self.last_update_time = time.time()  # 添加最后更新时间记录

            # 1. 确保数据集路径正确
            base_path = self.dataset_info['processed_path']
            dataset_structure = {
                'train': os.path.join(base_path, 'train', 'images'),
                'val': os.path.join(base_path, 'val', 'images'),
                'test': os.path.join(base_path, 'test', 'images'),
                'labels': {
                    'train': os.path.join(base_path, 'train', 'labels'),
                    'val': os.path.join(base_path, 'val', 'labels'),
                    'test': os.path.join(base_path, 'test', 'labels')
                }
            }
            
            # 验证目录结构
            for split in ['train', 'val', 'test']:
                images_dir = dataset_structure[split]
                labels_dir = dataset_structure['labels'][split]
                
                if not os.path.exists(images_dir):
                    raise FileNotFoundError(f"Missing images directory: {images_dir}")
                if not os.path.exists(labels_dir):
                    raise FileNotFoundError(f"Missing labels directory: {labels_dir}")
                
                print(f"Verified {split} directories:")
                print(f"  Images: {images_dir}")
                print(f"  Labels: {labels_dir}")
            
            # 2. 获取类别数量
            num_classes = self.dataset_info.get('stats', {}).get('categories', 0)
            if isinstance(num_classes, list):
                num_classes = len(num_classes)
            
            print(f"Number of classes: {num_classes}")
            
            # 3. 创建data.yaml文件
            yaml_path = os.path.join(base_path, 'data.yaml')
            data_config = {
                'path': base_path,  # dataset root dir
                'train': 'train/images',  # 使用相对路径
                'val': 'val/images',      # 使用相对路径
                'test': 'test/images',    # 使用相对路径
                'nc': num_classes,        # number of classes
                'names': {  # class names
                    i: f'class_{i}' for i in range(num_classes)
                }
            }
            
            # 写入data.yaml
            print(f"\nCreating data.yaml at {yaml_path} with configuration:")
            print(data_config)
            with open(yaml_path, 'w', encoding='utf-8') as f:
                yaml.safe_dump(data_config, f, allow_unicode=True)
            
            # 处理优化器名称，确保大写正确
            optimizer_map = {
                'sgd': 'SGD',
                'adam': 'Adam',
                'adamw': 'AdamW',
                'nadam': 'NAdam',
                'radam': 'RAdam',
                'rmsprop': 'RMSProp',
                'auto': 'auto'
            }
            
            # 获取优化器设置并转换为正确的大小写
            optimizer_name = self.training_params.get('optimizer', 'SGD').lower()
            optimizer_name = optimizer_map.get(optimizer_name, 'SGD')
            
            # 创建模型
            model = YOLO('yolov8n.pt')
            
            # 配置训练参数，移除 callbacks 参数
            train_args = {
                'data': os.path.join(self.dataset_info['processed_path'], 'data.yaml'),
                'epochs': self.training_params.get('epochs', 100),
                'imgsz': self.training_params.get('image_size', {}).get('width', 416),
                'batch': self.training_params.get('batch_size', 32),
                'device': 'cuda' if self.training_params.get('device') == '本地GPU' else 'cpu',
                'optimizer': self.training_params.get('optimizer', 'SGD'),
                'lr0': float(self.training_params.get('learning_rate', 0.001)),
                'workers': 4,
                'pretrained': True,
                'project': os.path.join(self.dataset_info['processed_path'], 'runs/train'),
                'name': 'exp',
                'exist_ok': True,
                'save_period': 1,  # 每个epoch保存一次模型
                'verbose': True,  # 显示详细训练信息
                'amp': False,  # 暂时关闭自动混合精度训练
                'rect': False,  # 使用矩形训练
                'cache': False,  # 禁用缓存
            }

            print("\nStarting YOLOv8 training with configuration:")
            for key, value in train_args.items():
                print(f"  {key}: {value}")

            # 使用模型的 add_callback 方法添加回调
            def on_train_epoch_end(trainer):
                try:
                    # 确保当前轮次是最新的
                    current_epoch = trainer.epoch
                    if not hasattr(self, 'last_epoch') or current_epoch != self.last_epoch:
                        self.last_epoch = current_epoch
                        
                        # 计算时间信息
                        current_time = time.time()
                        elapsed_time = current_time - self.start_time
                        
                        if current_epoch > 0:
                            avg_epoch_time = elapsed_time / current_epoch
                            remaining_epochs = self.total_epochs - current_epoch
                            estimated_remaining = avg_epoch_time * remaining_epochs
                        else:
                            avg_epoch_time = 0
                            estimated_remaining = 0

                        # 获取训练loss
                        train_box_loss = float(trainer.loss_items[0] if trainer.loss_items is not None else 0)
                        train_cls_loss = float(trainer.loss_items[1] if trainer.loss_items is not None else 0)
                        train_dfl_loss = float(trainer.loss_items[2] if trainer.loss_items is not None else 0)
                        train_total_loss = train_box_loss + train_cls_loss + train_dfl_loss

                        # 直接使用trainer的验证数据加载器
                        if hasattr(trainer, 'validator') and hasattr(trainer.validator, 'dataloader'):
                            val_loader = trainer.validator.dataloader
                        else:
                            print("Warning: No validator dataloader found in trainer")
                            val_loader = None

                        # 计算验证loss
                        if val_loader is not None:
                            val_losses = self.calculate_validation_loss(trainer, trainer.model, val_loader)
                            if val_losses:
                                val_total_loss = val_losses['val_loss']
                                print(f"\nValidation losses at epoch {current_epoch}:")
                                print(f"  Box loss: {val_losses['val_box_loss']:.4f}")
                                print(f"  Cls loss: {val_losses['val_cls_loss']:.4f}")
                                print(f"  Dfl loss: {val_losses['val_dfl_loss']:.4f}")
                                print(f"  Total loss: {val_total_loss:.4f}")
                            else:
                                val_total_loss = 0.0
                        else:
                            val_total_loss = 0.0

                        # 打印完整的metrics信息用于调试
                        print(f"Trainer metrics at epoch {current_epoch}:")
                        print(f"All metrics: {trainer.metrics}")
                        
                        # 获取验证loss并打印
                        print(f"Validation loss: {val_total_loss}")

                        # 准备状态信息
                        status = {
                            'epoch': f"{current_epoch + 1}/{self.total_epochs}",
                            'iteration': f"{(current_epoch + 1) * len(trainer.train_loader)}/{self.total_epochs * len(trainer.train_loader)}",
                            'learning_rate': f"{trainer.optimizer.param_groups[0]['lr']:.6f}",
                            'box_loss': f"{train_box_loss:.4f}",
                            'cls_loss': f"{train_cls_loss:.4f}",
                            'dfl_loss': f"{train_dfl_loss:.4f}",
                            'train_loss': f"{train_total_loss:.4f}",
                            'val_loss': f"{val_total_loss:.4f}",
                            'elapsed_time': time.strftime('%H:%M:%S', time.gmtime(elapsed_time)),
                            'remaining_time': time.strftime('%H:%M:%S', time.gmtime(estimated_remaining)),
                            'avg_epoch_time': time.strftime('%H:%M:%S', time.gmtime(avg_epoch_time))
                        }

                        # 发送状态更新
                        self.training_status_updated.emit(status)
                        
                        # 更新训练指标用于绘图
                        metrics_data = {
                            'epoch': current_epoch,
                            'train_loss': train_total_loss,
                            'val_loss': val_total_loss,
                            'map50': trainer.metrics.get('metrics/mAP50(B)', 0.0)
                        }
                        self.metrics_updated.emit(metrics_data)
                        self.training_status_updated.emit(status)
                        
                        # 更新最后更新时间
                        self.last_update_time = current_time
                    
                except Exception as e:
                    print(f"Error in callback: {str(e)}")
                    import traceback
                    traceback.print_exc()

            # 添加回调
            model.add_callback('on_train_epoch_end', on_train_epoch_end)

            # 开始训练
            results = model.train(**train_args)
            
            print("Training completed successfully")
            return results

        except Exception as e:
            error_msg = f"Error in YOLOv8 training: {str(e)}"
            print(error_msg)
            self.training_error.emit(error_msg)
            raise

    def stop_training(self):
        if self.is_training:
            try:
                # 保存检查点
                checkpoint_path = self.save_checkpoint()
                print(f"Checkpoint saved at: {checkpoint_path}")
                
                # 停止训练线程
                if self.training_thread and self.training_thread.isRunning():
                    self.training_thread.terminate()
                    self.training_thread.wait()
                
                self.is_training = False
                self.is_paused = False
                self._cleanup_training_state()
                self.train_manager.stop_training()
                
                # 通知用户检查点已保存
                self.training_stopped.emit()
                QtWidgets.QMessageBox.information(
                    None,
                    "Training Stopped",
                    f"Training has been stopped and checkpoint saved at:\n{checkpoint_path}"
                )
            except Exception as e:
                self.training_error.emit(f"停止训练失败: {str(e)}")

    def resume_training(self):
        """通用的训练恢复机制"""
        try:
            # 1. 检查训练状态
            if self.is_training:
                raise RuntimeError("Training is already in progress")

            # 2. 查找最新检查点
            checkpoint_info = self._find_latest_checkpoint()
            if not checkpoint_info:
                raise FileNotFoundError("No valid checkpoint found")
            
            checkpoint_dir, checkpoint_path = checkpoint_info

            # 3. 加载和验证检查点
            checkpoint = self._load_checkpoint(checkpoint_path)
            self._validate_checkpoint(checkpoint)

            # 4. 恢复训练状态
            self._restore_training_state(checkpoint)

            # 5. 根据模型类型恢复特定设置
            model_type = self.training_params.get('model', '').lower()
            if model_type == 'yolov8':
                self._resume_yolo_training(checkpoint)
            else:
                self._resume_custom_training(checkpoint)

            # 6. 发送恢复成功信号
            self._notify_resume_success(checkpoint)
            
            return True

        except Exception as e:
            self._handle_resume_error(e)
            return False

    def _find_latest_checkpoint(self):
        """查找最新的检查点"""
        try:
            checkpoint_base = os.path.join(self.dataset_info['processed_path'], 'checkpoints')
            if not os.path.exists(checkpoint_base):
                return None
            
            checkpoints = [d for d in os.listdir(checkpoint_base) if d.startswith('checkpoint_')]
            if not checkpoints:
                return None
            
            latest_checkpoint = max(checkpoints, key=lambda x: os.path.getctime(os.path.join(checkpoint_base, x)))
            checkpoint_dir = os.path.join(checkpoint_base, latest_checkpoint)
            checkpoint_path = os.path.join(checkpoint_dir, 'checkpoint.pt')
            
            return (checkpoint_dir, checkpoint_path) if os.path.exists(checkpoint_path) else None

        except Exception as e:
            print(f"Error finding latest checkpoint: {str(e)}")
            return None

    def _load_checkpoint(self, checkpoint_path):
        """加载检查点文件"""
        try:
            return torch.load(checkpoint_path)
        except Exception as e:
            raise RuntimeError(f"Failed to load checkpoint: {str(e)}")

    def _validate_checkpoint(self, checkpoint):
        """验证检查点数据的完整性"""
        required_keys = ['epoch', 'model_state', 'training_params', 'dataset_info']
        missing_keys = [key for key in required_keys if key not in checkpoint]
        if missing_keys:
            raise ValueError(f"Checkpoint missing required keys: {missing_keys}")
        
        # 检查模型状态字典的结构
        if 'model_state' in checkpoint:
            state_dict = checkpoint['model_state']
            if not isinstance(state_dict, dict):
                raise ValueError("Model state dict is not a dictionary")
            
            # 打印状态字典的键名结构，用于调试
            print("Model state dict structure:")
            for key in list(state_dict.keys())[:5]:  # 只打印前5个键以避免输出过多
                print(f"  {key}")

    def _restore_training_state(self, checkpoint):
        """恢复通用训练状态"""
        try:
            # 恢复训练参数
            self.training_params = checkpoint['training_params']
            self.dataset_info = checkpoint['dataset_info']
            self.training_metrics = checkpoint.get('training_metrics', {})
            
            # 更新训练管理器状态
            if hasattr(self.train_manager, 'current_epoch'):
                self.train_manager.current_epoch = checkpoint['epoch']
            if hasattr(self.train_manager, 'training_status'):
                self.train_manager.training_status = checkpoint.get('training_status', {})

        except Exception as e:
            raise RuntimeError(f"Failed to restore training state: {str(e)}")

    def _resume_yolo_training(self, checkpoint):
        """恢复YOLO模型训练"""
        try:
            # 创建新的YOLO模型实例
            model = YOLO('yolov8n.yaml')
            
            # 修正状态字典的键名
            fixed_state_dict = {}
            state_dict = checkpoint['model_state']
            
            for k, v in state_dict.items():
                # 处理键名中多余的 'model.' 前缀
                if k.startswith('model.model.'):
                    new_key = k.replace('model.model.', 'model.')
                elif not k.startswith('model.'):
                    new_key = f'model.{k}'
                else:
                    new_key = k
                fixed_state_dict[new_key] = v
            
            # 加载修正后的模型状态
            try:
                model.model.load_state_dict(fixed_state_dict, strict=True)
                print("Model state restored successfully")
            except Exception as e:
                print(f"Error loading state dict: {str(e)}")
                # 尝试非严格加载
                model.model.load_state_dict(fixed_state_dict, strict=False)
                print("Model state restored with non-strict loading")
            
            # 如果有优化器状态，也恢复它
            if 'optimizer_state' in checkpoint and checkpoint['optimizer_state']:
                try:
                    if not hasattr(model, 'optimizer'):
                        # 如果模型没有优化器，创建一个新的
                        model.optimizer = self._create_optimizer(model)
                    model.optimizer.load_state_dict(checkpoint['optimizer_state'])
                    print("Optimizer state restored successfully")
                except Exception as e:
                    print(f"Warning: Could not restore optimizer state: {e}")
            
            # 存储模型引用
            self.train_manager.yolo_model = model
            
            # 重新开始训练
            self.is_training = True
            self.training_thread = TrainingThread(self.train_yolo, {})
            self.training_thread.start()

        except Exception as e:
            raise RuntimeError(f"Failed to resume YOLO training: {str(e)}")

    def _create_optimizer(self, model, lr=0.01):
        """创建优化器"""
        return torch.optim.Adam(model.parameters(), lr=lr)

    def _resume_custom_training(self, checkpoint):
        """恢复自定义模型训练"""
        try:
            # 恢复模型状态
            if hasattr(self.train_manager, 'model'):
                self.train_manager.model.load_state_dict(checkpoint['model_state'])
                
            # 恢复优化器状态
            if 'optimizer_state' in checkpoint and hasattr(self.train_manager, 'optimizer'):
                self.train_manager.optimizer.load_state_dict(checkpoint['optimizer_state'])
            
            # 重新开始训练
            self.is_training = True
            self.training_thread = TrainingThread(self.train_manager.start_training, {})
            self.training_thread.start()

        except Exception as e:
            raise RuntimeError(f"Failed to resume custom training: {str(e)}")

    def _notify_resume_success(self, checkpoint):
        """发送恢复成功的通知"""
        self.training_resumed.emit()
        QtWidgets.QMessageBox.information(
            None,
            "Training Resumed",
            f"Training resumed from checkpoint at epoch {checkpoint.get('epoch', 0)}"
        )

    def _handle_resume_error(self, error):
        """统一处理恢复训练时的错误"""
        error_msg = str(error)
        print(f"Error resuming training: {error_msg}")
        self.training_error.emit(error_msg)
        
        if isinstance(error, FileNotFoundError):
            QtWidgets.QMessageBox.warning(None, "Resume Failed", error_msg)
        else:
            QtWidgets.QMessageBox.critical(None, "Resume Failed", error_msg)

    def set_device(self, device):
        try:
            if device == "本地CPU":
                torch.device("cpu")
            elif device == "本地GPU":
                if torch.cuda.is_available():
                    torch.device("cuda")
                else:
                    self.device_not_available.emit("此设备仅有CPU")
                    torch.device("cpu")
            elif device == "云端CPU":
                # 实现云端CPU训练的逻辑
                pass
            elif device == "云端GPU":
                # 实现云端GPU训练的逻辑
                pass
            
            self.train_manager.update_training_settings(device)
        except Exception as e:
            self.device_not_available.emit(str(e))

    def _handle_time_update(self, time_info):
        """处理时间更新信号"""
        formatted_time = {
            'elapsed': self._format_time(time_info['elapsed_time']),
            'remaining': self._format_time(time_info['estimated_remaining_time']),
            'avg_epoch': self._format_time(time_info.get('avg_epoch_time')),
            'current_epoch': time_info['current_epoch'],
            'total_epochs': time_info['total_epochs']
        }
        self.training_time_updated.emit(formatted_time)

    def _handle_status_update(self, status):
        """处理训练状态更新信号"""
        try:
            formatted_status = {
                'epoch': f"{status.get('epoch', 0)}/{self.training_params.get('epochs', 100)}",
                'iteration': f"{status.get('iteration', 0)}/{status.get('total_iterations', '-')}",
                'learning_rate': f"{status.get('learning_rate', 0.0):.6f}",
                'loss': f"{status.get('loss', 0.0):.4f}"
            }
            
            # 发送训练状态更新
            self.training_status_updated.emit(formatted_status)
            
            # 计算并发送指标更新
            metrics = {
                'epoch': status.get('epoch', 0),
                'train_loss': status.get('train_loss', 0.0),
                'val_loss': status.get('val_loss', 0.0),
                'map50': status.get('map50', 0.0)  # 添加map50
            }
            self.metrics_updated.emit(metrics)
            
        except Exception as e:
            print(f"处理状态更新时出错: {str(e)}")
            import traceback
            traceback.print_exc()

    # def _calculate_f1_score(self):
    #     """计算F1分数"""
    #     try:
    #         if not hasattr(self.train_manager, 'model') or self.train_manager.model is None:
    #             return 0.0
                
    #         # 这里添加实际的F1分数计算逻辑
    #         return 0.0  # 临时返回0
    #     except Exception as e:
    #         print(f"计算F1分数时出错: {str(e)}")
    #         return 0.0

    @staticmethod
    def _format_time(seconds):
        """将秒数转换为 HH:MM:SS 格式"""
        if seconds is None:
            return "--:--:--"
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        seconds = int(seconds % 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    def update_training_params(self, params):
        """更新训练参数"""
        try:
            print(f"更新训练参数: {params}")
            self.training_params = params
            
            # 更新 train_manager 的相关设置
            if 'model' in params:
                self.train_manager.update_model_config(
                    params['model'],
                    params.get('backbone', '')
                )
            
            if 'image_size' in params:
                self.train_manager.update_image_settings(
                    params['image_size'].get('width', 416),
                    params['image_size'].get('height', 416),
                    params['image_size'].get('channels', 3),
                    True  # aspect_ratio_locked
                )
            
            # 更新优化器设置
            self.train_manager.update_optimization_settings(
                epochs=int(params.get('epochs', 100)),
                learning_rate=float(params.get('learning_rate', 0.001)),
                optimizer=params.get('optimizer', 'SGD'),
                batch_size=int(params.get('batch_size', 32))
            )
            
            # 更新数据增强设置
            if 'data_augmentation' in params:
                aug_options = params['data_augmentation']['options']
                self.train_manager.update_augmentation_settings(
                    flip=aug_options.get('random_flip', False),
                    brightness=aug_options.get('random_brightness', False),
                    contrast=aug_options.get('random_contrast', False),
                    saturation=aug_options.get('random_saturation', False),
                    mirror=aug_options.get('mirror', False),
                    rotation=aug_options.get('random_rotation', False)
                )
            
            # 更新训练设备设置
            if 'device' in params:
                self.train_manager.update_training_settings(params['device'])
            
            print("训练参数更新完成")
            
        except Exception as e:
            print(f"更新训练参数时出错: {str(e)}")
            import traceback
            traceback.print_exc()
            raise

    def _handle_training_started(self):
        """处理训练开始事件"""
        try:
            print("Training started handler called")
            # 更新状态 - 使用 self 而不是 train_manager
            self.is_training = True
            self.is_paused = False
            
            # 记录开始时间
            self.start_time = time.time()
            self.total_pause_time = 0
            self.last_update_time = self.start_time
            
            # 重置训练指标
            self.training_metrics = {
                'epochs': [],
                'train_loss_values': [],
                'val_loss_values': [],
                'map50_values': []
            }
            
            # 如果 train_manager 存在，也更新它的状态
            if self.train_manager is not None:
                self.train_manager.is_training = True
                self.train_manager.is_paused = False
            
        except Exception as e:
            print(f"Error in training started handler: {str(e)}")
            import traceback
            traceback.print_exc()

    def _setup_signals(self):
        """设置所有信号连接"""
        if self._signals_connected:
            return
        
        # 连接 train_manager 的信号
        if hasattr(self.train_manager, 'time_updated'):
            self.train_manager.time_updated.connect(self._handle_time_update)
        if hasattr(self.train_manager, 'training_status_updated'):
            self.train_manager.training_status_updated.connect(self._handle_status_update)
        
        # 可以添加其他信号连接
        
        self._signals_connected = True

    def calculate_validation_loss(self, trainer, model, val_loader):
        """计算验证集的loss"""
        try:
            model.eval()
            total_loss = 0.0
            box_loss = 0.0
            cls_loss = 0.0
            dfl_loss = 0.0
            num_batches = 0

            with torch.no_grad():
                for batch_idx, batch in enumerate(val_loader):
                    try:
                        # 1. 准备输入数据
                        images = batch['img']
                        if isinstance(images, torch.ByteTensor):
                            images = images.float() / 255.0
                        
                        device = next(model.parameters()).device
                        images = images.to(device)
                        
                        # 2. 准备目标数据
                        batch_idx_tensor = batch['batch_idx'].to(device)
                        cls_tensor = batch['cls'].to(device)
                        bboxes_tensor = batch['bboxes'].to(device)
                        
                        # 3. 转换数据类型
                        batch_idx_tensor = batch_idx_tensor.float()
                        cls_tensor = cls_tensor.float()
                        bboxes_tensor = bboxes_tensor.float()
                        
                        # 4. 创建目标张量
                        num_targets = len(batch_idx_tensor)
                        if num_targets > 0:
                            targets_reshaped = torch.zeros((num_targets, 6), device=device)
                            targets_reshaped[:, 0] = batch_idx_tensor
                            targets_reshaped[:, 1] = cls_tensor.squeeze(-1)
                            targets_reshaped[:, 2:] = bboxes_tensor
                            
                            # 5. 前向传播
                            preds = model(images)
                            
                            # 打印预测输出的详细信息
                            if isinstance(preds, tuple) and len(preds) == 2:
                                pred_distri, pred_scores = preds
                                print(f"\nPrediction details for batch {batch_idx}:")
                                print(f"pred_distri shape: {pred_distri.shape}")
                                if isinstance(pred_scores, list):
                                    print("pred_scores shapes:")
                                    for i, p in enumerate(pred_scores):
                                        print(f"  score {i}: {p.shape}")
                                else:
                                    print(f"pred_scores shape: {pred_scores.shape}")
                            
                            # 6. 准备损失计算的输入
                            try:
                                # 创建一个包含所有必要信息的批次字典
                                batch_dict = {
                                    'batch_idx': batch_idx_tensor,
                                    'cls': cls_tensor,
                                    'bboxes': bboxes_tensor,
                                    'img': images,
                                    'targets': targets_reshaped
                                }
                                
                                # 计算损失
                                if hasattr(model, 'module'):
                                    loss, loss_items = model.module.criterion(preds, batch_dict)
                                else:
                                    loss, loss_items = model.criterion(preds, batch_dict)
                                
                                # 7. 累加损失
                                if isinstance(loss, torch.Tensor):
                                    # 使用损失权重
                                    box_weight = 7.5  # 边界框损失权重
                                    cls_weight = 0.5  # 分类损失权重
                                    dfl_weight = 1.5  # DFL损失权重
                                    
                                    # 获取各个损失项
                                    batch_box_loss = float(loss_items[0].item())
                                    batch_cls_loss = float(loss_items[1].item())
                                    batch_dfl_loss = float(loss_items[2].item())
                                    
                                    # 计算加权总损失
                                    batch_total_loss = (
                                        box_weight * batch_box_loss + 
                                        cls_weight * batch_cls_loss + 
                                        dfl_weight * batch_dfl_loss
                                    )
                                    
                                    # 累加损失
                                    total_loss += batch_total_loss
                                    box_loss += batch_box_loss
                                    cls_loss += batch_cls_loss
                                    dfl_loss += batch_dfl_loss
                                    num_batches += 1
                                    
                                    print(f"\nBatch {batch_idx} losses:")
                                    print(f"  Box loss: {batch_box_loss:.4f}")
                                    print(f"  Cls loss: {batch_cls_loss:.4f}")
                                    print(f"  Dfl loss: {batch_dfl_loss:.4f}")
                                    print(f"  Total weighted loss: {batch_total_loss:.4f}")
                                
                            except Exception as e:
                                print(f"Error computing loss for batch {batch_idx}: {str(e)}")
                                print(f"Targets shape: {targets_reshaped.shape}")
                                print(f"Batch size: {images.shape[0]}")
                                continue
                            
                    except Exception as e:
                        print(f"Error processing batch {batch_idx}: {str(e)}")
                        import traceback
                        traceback.print_exc()
                        continue

                # 返回平均损失
                if num_batches > 0:
                    return {
                        'val_loss': total_loss / num_batches,
                        'val_box_loss': box_loss / num_batches,
                        'val_cls_loss': cls_loss / num_batches,
                        'val_dfl_loss': dfl_loss / num_batches
                    }
                
                return None

        except Exception as e:
            print(f"Error in validation: {str(e)}")
            import traceback
            traceback.print_exc()
            return None

    def _cleanup_training_state(self):
        """清理训练状态"""
        self.is_training = False
        self.is_paused = False
        self._training_started = False
        
        if self.training_thread:
            if self.training_thread.isRunning():
                self.training_thread.terminate()
                self.training_thread.wait()
            self.training_thread = None
        
        if hasattr(self, 'model'):
            del self.model
        
        # 重置训练指标
        self.training_metrics = {
            'epochs': [],
            'train_loss_values': [],
            'val_loss_values': [],
            'map50_values': []
        }

    def save_checkpoint(self, is_cloud=False):
        try:
            # 创建检查点目录结构
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            checkpoint_base = os.path.join(self.dataset_info['processed_path'], 'checkpoints')
            checkpoint_dir = os.path.join(checkpoint_base, f'checkpoint_{timestamp}')
            
            # 获取当前正在训练的模型
            model = None
            if hasattr(self.train_manager, 'model'):
                model = self.train_manager.model
            elif hasattr(self.train_manager, 'yolo_model'):
                model = self.train_manager.yolo_model
            elif hasattr(self, 'model'):
                model = self.model
            
            if model is None:
                print("Debug info:")
                print(f"train_manager attributes: {dir(self.train_manager)}")
                print(f"training_manager attributes: {dir(self)}")
                raise AttributeError("No model found in either train_manager or self")
            
            checkpoint = {
                'epoch': getattr(self.train_manager, 'current_epoch', 0),
                'model_state': model.state_dict(),
                'optimizer_state': self.train_manager.optimizer.state_dict() if hasattr(self.train_manager, 'optimizer') else None,
                'training_status': getattr(self.train_manager, 'training_status', {}),
                'training_metrics': getattr(self, 'training_metrics', {}),
                'timestamp': timestamp,
                'training_params': self.training_params,
                'dataset_info': self.dataset_info
            }
            
            # 本地检查点保存
            os.makedirs(checkpoint_dir, exist_ok=True)
            checkpoint_path = os.path.join(checkpoint_dir, 'checkpoint.pt')
            torch.save(checkpoint, checkpoint_path)
            
            # 保存配置信息
            config_path = os.path.join(checkpoint_dir, 'config.yaml')
            with open(config_path, 'w', encoding='utf-8') as f:
                yaml.safe_dump({
                    'training_params': self.training_params,
                    'dataset_info': self.dataset_info,
                    'timestamp': timestamp,
                    'epoch': getattr(self.train_manager, 'current_epoch', 0),
                }, f, allow_unicode=True)
            
            print(f"Checkpoint saved to {checkpoint_path}")
            return checkpoint_dir
            
        except Exception as e:
            print(f"Error saving checkpoint: {str(e)}")
            print("\nDebug information:")
            print(f"train_manager type: {type(self.train_manager)}")
            print(f"train_manager attributes: {dir(self.train_manager)}")
            import traceback
            traceback.print_exc()
            raise

def compute_loss(preds, targets, model):
    """计算损失"""
    try:
        if not isinstance(preds, (torch.Tensor, list)):
            raise ValueError(f"Invalid predictions type: {type(preds)}")
            
        if not isinstance(targets, torch.Tensor):
            raise ValueError(f"Invalid targets type: {type(targets)}")
            
        if hasattr(model, 'module'):
            loss_items = model.module.loss(preds, targets)
        else:
            loss_items = model.loss(preds, targets)
        
        # 确保获取正确的损失值
        if isinstance(loss_items, tuple):
            loss, loss_items = loss_items
        else:
            loss = loss_items.sum() if isinstance(loss_items, torch.Tensor) else sum(loss_items)
            
        # 确保loss是标量
        if isinstance(loss, torch.Tensor):
            loss = loss.float()
            
        # 验证返回值
        if not isinstance(loss, (float, torch.Tensor)):
            raise ValueError(f"Invalid loss type: {type(loss)}")
        
        return loss, loss_items
        
    except Exception as e:
        print(f"Error in compute_loss: {str(e)}")
        raise




