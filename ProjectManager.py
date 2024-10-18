import json
import os
from datetime import datetime


class ProjectManager:
    def __init__(self, file_path):
        self.file_path = file_path
        self.project_data = {}

        if os.path.exists(self.file_path):
            self.load_project()
        else:
            self.initialize_project()

    def initialize_project(self, name="New Project", description=""):
        """初始化一个新的项目结构"""
        self.project_data = {
            "project_id": self.generate_unique_id(),
            "name": name,
            "description": description,
            "created_at": self.current_time(),
            "updated_at": self.current_time(),
            "status": "in_progress",
            "paths": {
                "dataset": "",
                "model": "",
                "output": "",
                "logs": ""
            },
            "dataset": {},
            "training": {},
            "evaluation": {},
            "export": {}
        }
        self.save_project()

    def load_project(self):
        """加载现有项目的 JSON 数据"""
        with open(self.file_path, 'r') as f:
            self.project_data = json.load(f)

    def save_project(self):
        """将项目数据保存到 JSON 文件中"""
        self.project_data['updated_at'] = self.current_time()
        with open(self.file_path, 'w') as f:
            json.dump(self.project_data, f, indent=4)

    def update_project(self, key, value):
        """更新项目数据的某一项"""
        if key in self.project_data:
            self.project_data[key] = value
            self.save_project()
        else:
            raise KeyError(f"Key '{key}' does not exist in project data.")

    def update_paths(self, dataset="", model="", output="", logs=""):
        """更新项目的路径信息"""
        self.project_data["paths"]["dataset"] = dataset
        self.project_data["paths"]["model"] = model
        self.project_data["paths"]["output"] = output
        self.project_data["paths"]["logs"] = logs
        self.save_project()

    def update_dataset(self, dataset_info):
        """更新项目中的数据集信息"""
        self.project_data["dataset"] = dataset_info
        self.save_project()

    def update_training(self, training_info):
        """更新项目中的训练信息"""
        self.project_data["training"] = training_info
        self.save_project()

    def update_evaluation(self, evaluation_info):
        """更新项目中的评估信息"""
        self.project_data["evaluation"] = evaluation_info
        self.save_project()

    def update_export(self, export_info):
        """更新项目中的导出信息"""
        self.project_data["export"] = export_info
        self.save_project()

    @staticmethod
    def generate_unique_id():
        """生成唯一的项目 ID"""
        return datetime.now().strftime("%Y%m%d%H%M%S%f")

    @staticmethod
    def current_time():
        """获取当前时间的 ISO 格式字符串"""
        return datetime.now().isoformat()

if __name__ == "__main__":
    # 示例用法
    project_manager = ProjectManager("my_ai_project.json")

    # 更新项目信息
    project_manager.update_paths(
        dataset="/path/to/dataset/",
        model="/path/to/models/",
        output="/path/to/outputs/",
        logs="/path/to/logs/"
    )

    # 更新数据集，包括数据增广和数据拆分
    project_manager.update_dataset({
        "name": "CIFAR-10",
        "description": "Dataset for image classification.",
        "source": "https://www.cs.toronto.edu/~kriz/cifar.html",
        "preprocessing": {
            "steps": ["Normalization", "Augmentation"],
            "params": {
                "resize": "32x32",
                "normalization": {"mean": [0.4914, 0.4822, 0.4465], "std": [0.247, 0.243, 0.261]}
            }
        },
        "augmentation": {
            "enabled": True,
            "techniques": ["RandomCrop", "HorizontalFlip"],
            "params": {
                "RandomCrop": {"size": [28, 28]},
                "HorizontalFlip": {"probability": 0.5}
            }
        },
        "splits": {
            "train": 0.8,
            "validation": 0.1,
            "test": 0.1,
            "random_seed": 42
        },
        "loaded": True
    })
