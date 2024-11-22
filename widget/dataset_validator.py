import os
import json
import xml.etree.ElementTree as ET
import re

class DatasetValidator:
    """数据集验证器类"""
    
    @staticmethod
    def get_format_guide(format_type):
        """获取不同格式数据集的目录结构说明"""
        guides = {
            "COCO": (
                "dataset_root/\n"
                "├── images/\n"
                "│   ├── train2017/\n"
                "│   ├── val2017/\n"
                "│   └── test2017/\n"
                "└── annotations/\n"
                "    ├── instances_train2017.json\n"
                "    ├── instances_val2017.json\n"
                "    └── instances_test2017.json"
            ),
            "VOC": (
                "dataset_root/\n"
                "├── Annotations/\n"
                "│   ├── 000001.xml\n"
                "│   └── ...\n"
                "├── JPEGImages/\n"
                "│   ├── 000001.jpg\n"
                "│   └── ...\n"
                "├── ImageSets/\n"
                "│   └── Main/\n"
                "│       ├── train.txt\n"
                "│       ├── val.txt\n"
                "│       └── test.txt\n"
                "└── labels/\n"
                "    ├── 000001.txt\n"
                "    └── ..."
            ),
            "YOLO": (
                "dataset_root/\n"
                "├── images/\n"
                "│   ├── train/\n"
                "│   ├── val/\n"
                "│   └── test/\n"
                "├── labels/\n"
                "│   ├── train/\n"
                "│   ├── val/\n"
                "│   └── test/\n"
                "└── data.yaml"
            )
        }
        return guides.get(format_type, "")

    @staticmethod
    def validate_dataset(path, format_type):
        """验证数据集格式和完整性"""
        validator_method = getattr(DatasetValidator, f'validate_{format_type.lower()}_dataset', None)
        if not validator_method:
            raise ValueError(f"不支持的数据集格式: {format_type}")
        
        return validator_method(path)

    @staticmethod
    def validate_coco_dataset(path):
        """验证COCO格式数据集"""
        try:
            # 检查annotations目录
            ann_path = os.path.join(path, 'annotations')
            if not os.path.exists(ann_path):
                return False, "未找到annotations目录", None
                
            # 检查images目录
            img_path = os.path.join(path, 'images')
            if not os.path.exists(img_path):
                return False, "未找到images目录", None
                
            # 读取并解析annotations文件
            json_files = [f for f in os.listdir(ann_path) if f.endswith('.json')]
            if not json_files:
                return False, "annotations目录中未找到json文件", None
                
            # 读取第一个json文件获取数据集信息
            with open(os.path.join(ann_path, json_files[0])) as f:
                data = json.load(f)
                dataset_info = {
                    'format': 'COCO',
                    'images': len(data.get('images', [])),
                    'categories': len(data.get('categories', [])),
                    'annotations': len(data.get('annotations', [])),
                    'path': path
                }
            return True, "", dataset_info
            
        except Exception as e:
            return False, f"解析COCO数据集时发生错误: {str(e)}", None

    @staticmethod
    def validate_voc_dataset(path):
        """验证VOC格式数据集"""
        try:
            # 检查必要的目录
            annotations_path = os.path.join(path, 'Annotations')
            images_path = os.path.join(path, 'JPEGImages')
            
            if not os.path.exists(annotations_path):
                return False, "未找到Annotations目录", None
            if not os.path.exists(images_path):
                return False, "未找到JPEGImages目录", None
            
            # 统计数据集信息
            xml_files = [f for f in os.listdir(annotations_path) if f.endswith('.xml')]
            if not xml_files:
                return False, "Annotations目录中未找到xml文件", None
                
            # 解析第一个XML文件获取类别信息
            categories = set()
            for xml_file in xml_files[:100]:  # 只检查前100个文件
                tree = ET.parse(os.path.join(annotations_path, xml_file))
                root = tree.getroot()
                for obj in root.findall('.//object/name'):
                    categories.add(obj.text)
            
            dataset_info = {
                'format': 'VOC',
                'images': len(xml_files),
                'categories': len(categories),
                'annotations': sum(len(ET.parse(os.path.join(annotations_path, f)).findall('.//object')) 
                                 for f in xml_files[:100]),  # 估算值
                'path': path
            }
            return True, "", dataset_info
            
        except Exception as e:
            return False, f"解析VOC数据集时发生错误: {str(e)}", None

    @staticmethod
    def validate_yolo_dataset(path):
        """验证YOLO格式数据集"""
        try:
            print(f"\n正在验证路径: {path}")
            print(f"目录内容: {os.listdir(path)}")
            
            # 检查必要的文件
            data_yaml = os.path.join(path, 'data.yaml')
            images_path = os.path.join(path, 'images')
            labels_path = os.path.join(path, 'labels')
            
            if not os.path.exists(data_yaml):
                return False, f"未找到data.yaml文件", None
                
            if not os.path.exists(images_path):
                return False, f"未找到images目录", None
            
            if not os.path.exists(labels_path):
                return False, f"未找到labels目录", None
            
            # 统计数据集信息
            image_files = []
            for root, _, files in os.walk(images_path):
                for file in files:
                    if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                        image_files.append(os.path.join(root, file))
            
            if not image_files:
                return False, f"在目录 {images_path} 中未找到任何图片文件", None
            
            # 获取标签文件
            label_files = []
            for root, _, files in os.walk(labels_path):
                for file in files:
                    if file.endswith('.txt'):
                        label_files.append(os.path.join(root, file))
            
            if not label_files:
                return False, f"在目录 {labels_path} 中未找到任何标签文件", None
            
            # 读取类别信息
            try:
                with open(data_yaml, 'r', encoding='utf-8') as f:
                    yaml_data = f.read()
                    nc_match = re.search(r'nc:\s*(\d+)', yaml_data)
                    num_classes = int(nc_match.group(1)) if nc_match else 0
            except Exception as e:
                print(f"Warning: Error reading data.yaml: {str(e)}")
                num_classes = 0
            
            dataset_info = {
                'format': 'YOLO',
                'images': len(image_files),
                'categories': num_classes,
                'annotations': len(label_files),
                'path': path,
                'split': {
                    'train': 0.7,
                    'val': 0.2,
                    'test': 0.1
                }
            }
            
            return True, "", dataset_info
            
        except Exception as e:
            return False, f"验证YOLO数据集时发生错误: {str(e)}", None

    @staticmethod
    def get_category_count(labels_dir):
        """获取数据集中的类别数量"""
        try:
            class_ids = set()
            for root, _, files in os.walk(labels_dir):
                for file in files:
                    if file.endswith('.txt'):
                        with open(os.path.join(root, file), 'r') as f:
                            for line in f:
                                class_id = int(line.split()[0])
                                class_ids.add(class_id)
            
            return max(class_ids) + 1 if class_ids else 0
            
        except Exception as e:
            print(f"Warning: Error counting categories: {str(e)}")
            return 0 