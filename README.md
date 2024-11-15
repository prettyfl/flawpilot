涂层缺陷视觉检测训练管理平台

## 环境准备

- 安装anaconda
- 创建虚拟环境
- 激活虚拟环境
- 安装依赖包 pip install -r requirements.txt
- pytoch 安装失败解决办法：pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu118

## 数据集标准

- 安装labelme
- 标注数据
- 导出json标注文件
- 转成VOC2007数据集

## 训练模型

- 主干支持列表：
  - ```
    backbone = ['mobilenet','xception']
    ```

### 数据集参数设置


### 模型参数设置
