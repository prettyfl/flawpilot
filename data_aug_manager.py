from PyQt5.QtCore import QObject, pyqtSignal
import torch

class DataAugManager(QObject):
    augmentation_settings_changed = pyqtSignal(dict)

    def __init__(self):
        super().__init__()
        self.settings = {
            'enabled': False,
            'random_flip': False,
            'random_brightness': False,
            'random_contrast': False,
            'random_saturation': False,
            'mirror': False,
            'random_rotation': False
        }
        self.hardware_resources = self.detect_hardware_resources()

    def detect_hardware_resources(self):
        # Detect available hardware resources
        if torch.cuda.is_available():
            return 'GPU'
        else:
            return 'CPU'

    def optimize_augmentation_order(self):
        # Determine optimal order based on hardware resources
        if self.hardware_resources == 'GPU':
            # Example order for GPU
            self.settings['augmentation_order'] = ['random_flip', 'random_rotation', 'random_brightness', 'random_contrast', 'random_saturation', 'mirror']
        else:
            # Example order for CPU
            self.settings['augmentation_order'] = ['random_brightness', 'random_contrast', 'random_saturation', 'random_flip', 'random_rotation', 'mirror']
        
        # Detect conflicts and provide suggestions
        self.detect_conflicts()

    def detect_conflicts(self):
        # Example conflict detection logic
        if self.settings['random_flip'] and self.settings['mirror']:
            print("Warning: 'random_flip' and 'mirror' may conflict. Consider disabling one for better performance.")

    def get_performance_tips(self):
        # Provide performance tips based on selected augmentations
        tips = []
        if self.settings['random_brightness']:
            tips.append("Random brightness can be computationally expensive on CPU.")
        if self.settings['random_rotation']:
            tips.append("Random rotation is GPU-optimized.")
        return tips

    def update_settings(self, option, value):
        if option in self.settings:
            self.settings[option] = value
            self.optimize_augmentation_order()
            self.augmentation_settings_changed.emit(self.settings)

    def get_settings(self):
        return self.settings
