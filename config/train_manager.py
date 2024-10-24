import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PyQt5.QtCore import QObject, pyqtSignal

class TrainManager(QObject):
    # 定义信号
    model_changed = pyqtSignal(str)
    image_settings_changed = pyqtSignal(dict)
    optimization_settings_changed = pyqtSignal(dict)
    augmentation_settings_changed = pyqtSignal(dict)
    training_status_updated = pyqtSignal(dict)

    def __init__(self):
        super().__init__()
        self.model_config = {}
        self.image_settings = {}
        self.optimization_settings = {}
        self.augmentation_settings = {}
        self.training_settings = {}
        self.training_status = {}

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

    def update_optimization_settings(self, batch_size, epochs, learning_rate, optimizer):
        self.optimization_settings = {
            'batch_size': batch_size,
            'epochs': epochs,
            'learning_rate': learning_rate,
            'optimizer': optimizer
        }
        self.optimization_settings_changed.emit(self.optimization_settings)

    def update_augmentation_settings(self, flip, brightness, contrast, saturation, mirror, rotation):
        self.augmentation_settings = {
            'flip': flip,
            'brightness': brightness,
            'contrast': contrast,
            'saturation': saturation,
            'mirror': mirror,
            'rotation': rotation
        }
        self.augmentation_settings_changed.emit(self.augmentation_settings)

    def update_training_settings(self, device):
        self.training_settings['device'] = device

    def start_training(self):
        # 这里应该包含实际的训练逻辑
        print("Training started...")
        # 模拟训练过程
        for epoch in range(self.optimization_settings['epochs']):
            loss = np.random.rand()
            accuracy = np.random.rand()
            self.update_training_status(epoch, loss, accuracy)

    def update_training_status(self, epoch, loss, accuracy):
        self.training_status = {
            'epoch': epoch,
            'loss': loss,
            'accuracy': accuracy
        }
        self.training_status_updated.emit(self.training_status)

    def stop_training(self):
        print("Training stopped.")

    def resume_training(self):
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
