# 训练管理器
from PyQt5.QtCore import QObject, pyqtSignal
import torch

class TrainingManager(QObject):
    training_started = pyqtSignal()
    training_paused = pyqtSignal()  # 添加暂停信号
    training_stopped = pyqtSignal()
    training_resumed = pyqtSignal()
    training_completed = pyqtSignal()
    training_error = pyqtSignal(str)
    training_progress_updated = pyqtSignal(dict)
    device_not_available = pyqtSignal(str)

    def __init__(self, train_manager):
        super().__init__()
        self.train_manager = train_manager
        self.is_training = False
        self.is_paused = False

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

    def update_training_progress(self, progress_info):
        self.training_progress_updated.emit(progress_info)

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




