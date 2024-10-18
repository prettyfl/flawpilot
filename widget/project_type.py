from enum import Enum


class ProjectType(Enum):
    SEMANTIC_SEGMENTATION = "Semantic Segmentation"
    INSTANCE_SEGMENTATION = "Instance Segmentation"
    DEEP_OCR = "DeepOCR"
    OBJECT_DETECTION = "Object Detection"
    ANOMALY_DETECTION = "Anomaly Detection"
    CLASSIFICATION = "Classification"

    @classmethod
    def list_types(cls):
        return list(cls)

    @classmethod
    def from_string(cls, type_str):
        for type_enum in cls:
            if type_enum.value == type_str:
                return type_enum
        raise ValueError(f"Unknown project type: {type_str}")


if __name__ == "__main__":
    # 获取枚举成员
    project_type = ProjectType.INSTANCE_SEGMENTATION
    print(project_type)  # 输出: ProjectType.INSTANCE_SEGMENTATION

    # 获取枚举成员的值
    print(project_type.value)  # 输出: Instance Segmentation

    # 列出所有项目类型
    print(ProjectType.list_types())
    # 输出: [<ProjectType.SEMANTIC_SEGMENTATION: 'Semantic Segmentation'>,
    # <ProjectType.INSTANCE_SEGMENTATION: 'Instance Segmentation'>,
    # <ProjectType.DEEP_OCR: 'DeepOCR'>,
    # <ProjectType.OBJECT_DETECTION: 'Object Detection'>,
    # <ProjectType.ANOMALY_DETECTION: 'Anomaly Detection'>,
    # <ProjectType.CLASSIFICATION: 'Classification'>]

    # 通过字符串获取对应的枚举成员
    project_type = ProjectType.from_string("Classification")
    print(project_type)  # 输出: ProjectType.CLASSIFICATION
