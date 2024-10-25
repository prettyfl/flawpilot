import torch
import torchvision.transforms.functional as TF
import random
import math

class ImageAugmentation:
    @staticmethod
    def random_horizontal_flip(image, p=0.5):
        """
        随机水平翻转图像
        :param image: 输入图像 (PyTorch tensor, shape: [C, H, W])
        :param p: 执行翻转的概率
        :return: 可能被翻转的图像
        """
        if random.random() < p:
            return TF.hflip(image)
        return image

    @staticmethod
    def random_brightness_adjustment(image, brightness_factor_range=(0.5, 1.5)):
        """
        随机调整图像亮度
        :param image: 输入图像 (PyTorch tensor, shape: [C, H, W])
        :param brightness_factor_range: 亮度调整因子的范围
        :return: 亮度被调整的图像
        """
        brightness_factor = random.uniform(*brightness_factor_range)
        return TF.adjust_brightness(image, brightness_factor)

    @staticmethod
    def random_contrast_adjustment(image, contrast_factor_range=(0.5, 1.5)):
        """
        随机调整图像对比度
        :param image: 输入图像 (PyTorch tensor, shape: [C, H, W])
        :param contrast_factor_range: 对比度调整因子的范围
        :return: 对比度被调整的图像
        """
        contrast_factor = random.uniform(*contrast_factor_range)
        return TF.adjust_contrast(image, contrast_factor)

    @staticmethod
    def random_saturation_adjustment(image, saturation_factor_range=(0.5, 1.5)):
        """
        随机调整图像饱和度
        :param image: 输入图像 (PyTorch tensor, shape: [C, H, W])
        :param saturation_factor_range: 饱和度调整因子的范围
        :return: 饱和度被调整的图像
        """
        saturation_factor = random.uniform(*saturation_factor_range)
        return TF.adjust_saturation(image, saturation_factor) 

    @staticmethod
    def random_rotation_with_padding(image, angle_range=(-30, 30), padding_mode='reflect'):
        """
        使用重复填充进行随机旋转图像
        :param image: 输入图像 (PyTorch tensor, shape: [C, H, W])
        :param angle_range: 旋转角度范围（度）
        :param padding_mode: 填充模式，可以是 'reflect', 'edge', 'constant'
        :return: 被旋转的图像
        """
        angle = random.uniform(*angle_range)
        
        # 计算旋转后的图像大小
        h, w = image.shape[-2:]
        diagonal = math.sqrt(h**2 + w**2)
        pad_size = int((diagonal - min(h, w)) / 2) + 1
        
        # 使用重复填充扩展图像
        padded_image = TF.pad(image, padding=pad_size, padding_mode=padding_mode)
        
        # 旋转填充后的图像
        rotated_image = TF.rotate(padded_image, angle)
        
        # 裁剪回原始大小
        crop_size = min(rotated_image.shape[-2:])
        return TF.center_crop(rotated_image, (crop_size, crop_size))

    @staticmethod
    def mirror(image):
        """
        镜像图像（左右翻转）
        :param image: 输入图像 (PyTorch tensor, shape: [C, H, W])
        :return: 镜像后的图像
        """
        return TF.hflip(image)

    @staticmethod
    def apply_augmentations(image, settings):
        """
        根据设置应用多种数据增强
        :param image: 输入图像 (PyTorch tensor, shape: [C, H, W])
        :param settings: 数据增强设置字典
        :return: 增强后的图像
        """
        if settings['random_flip']:
            image = ImageAugmentation.random_horizontal_flip(image)
        
        if settings['random_brightness']:
            image = ImageAugmentation.random_brightness_adjustment(image)
        
        if settings['random_contrast']:
            image = ImageAugmentation.random_contrast_adjustment(image)
        
        if settings['random_saturation']:
            image = ImageAugmentation.random_saturation_adjustment(image)
        
        if settings['random_rotation']:
            image = ImageAugmentation.random_rotation_with_padding(image)
        
        if settings['mirror']:
            image = ImageAugmentation.mirror(image)
        
        return image
