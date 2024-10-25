from PyQt5.QtCore import QObject, pyqtSignal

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

    def update_settings(self, setting_name, value):
        if setting_name in self.settings:
            self.settings[setting_name] = value
            self.augmentation_settings_changed.emit(self.settings)

    def get_settings(self):
        return self.settings
