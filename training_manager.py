# 训练管理器
from PyQt5.QtCore import QObject, pyqtSignal
import torch
from sklearn.metrics import f1_score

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

    def __init__(self, train_manager):
        super().__init__()  # 确保调用父类的__init__
        self.train_manager = train_manager
        self._dataset_info = None
        self.is_training = False
        self.is_paused = False
        self.training_params = {}  # 添加训练参数存储

        # 连接train_manager的信号
        if hasattr(self.train_manager, 'time_updated'):
            self.train_manager.time_updated.connect(self._handle_time_update)
        if hasattr(self.train_manager, 'training_status_updated'):
            self.train_manager.training_status_updated.connect(self._handle_status_update)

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
            'loss_values': [],
            'f1_scores': []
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
        if self.is_training and not self.is_paused:
            # 如果正在训练，则暂停
            self.pause_training()
            return
            
        try:
            self.is_training = True
            self.is_paused = False
            self.training_started.emit()
            self.train_manager.start_training()
        except Exception as e:
            self.training_error.emit(str(e))

    def pause_training(self):
        if self.is_training and not self.is_paused:
            try:
                self.is_paused = True
                # 根据训练模式选择暂停方法
                if self.train_manager.training_settings.get('device', '').startswith('云端'):
                    self.train_manager.pause_cloud_training()
                else:
                    self.train_manager.pause_local_training()
                self.training_paused.emit()
            except Exception as e:
                self.training_error.emit(f"暂停训练失败: {str(e)}")

    def stop_training(self):
        if self.is_training:
            try:
                # 在完全停止前保存最终检查点
                if not self.is_paused:
                    self.train_manager.pause_training()
                self.is_training = False
                self.is_paused = False
                self.train_manager.stop_training()
                self.training_stopped.emit()
            except Exception as e:
                self.training_error.emit(f"停止训练失败: {str(e)}")

    def resume_training(self):
        if self.is_paused:
            try:
                self.is_paused = False
                # 根据训练模式选择恢复方法
                if self.train_manager.training_settings.get('device', '').startswith('云端'):
                    self.train_manager.resume_cloud_training()
                else:
                    self.train_manager.resume_local_training()
                self.training_resumed.emit()
            except Exception as e:
                self.training_error.emit(f"恢复训练失败: {str(e)}")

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
            # 从训练参数中获取总epochs数
            total_epochs = self.training_params.get('epochs', 100)
            
            formatted_status = {
                'epoch': f"{status.get('epoch', 0)}/{total_epochs}",
                'iteration': f"{status.get('iteration', 0)}/{status.get('total_iterations', '-')}",
                'learning_rate': f"{status.get('learning_rate', 0.0):.6f}",
                'loss': f"{status.get('loss', 0.0):.4f}"
            }
            
            # 发送训练状态更新
            self.training_status_updated.emit(formatted_status)
            
            # 计算并发送指标更新
            metrics = {
                'epoch': status.get('epoch', 0),
                'loss': status.get('loss', 0.0),
                'f1_score': self._calculate_f1_score() if hasattr(self, '_calculate_f1_score') else 0.0
            }
            self.metrics_updated.emit(metrics)
            
        except Exception as e:
            print(f"处理状态更新时出错: {str(e)}")
            import traceback
            traceback.print_exc()

    def _calculate_f1_score(self):
        """计算F1分数"""
        try:
            if not hasattr(self.train_manager, 'model') or self.train_manager.model is None:
                return 0.0
                
            # 这里添加实际的F1分数计算逻辑
            return 0.0  # 临时返回0
        except Exception as e:
            print(f"计算F1分数时出错: {str(e)}")
            return 0.0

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




