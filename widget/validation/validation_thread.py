import os
import time
import torch
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal
import shutil
from ultralytics import YOLO

class ValidationThread(QThread):
    """验证进程"""
    progress_updated = pyqtSignal(int)
    result_ready = pyqtSignal(dict)
    error_occurred = pyqtSignal(str)
    prediction_ready = pyqtSignal(str, str)
    
    def __init__(self, config, dataset_info):
        super().__init__()
        self.config = config
        self.dataset_info = dataset_info
        self._is_running = True
        
        # 添加 dataset_yaml 的初始化
        self.dataset_yaml = os.path.join(self.dataset_info['processed_path'], 'data.yaml')
        if not os.path.exists(self.dataset_yaml):
            # 如果在根目录找不到，尝试在其他可能的位置查找
            alternate_paths = [
                os.path.join(self.dataset_info['processed_path'], 'datasets', 'data.yaml'),
                os.path.join(os.path.dirname(self.dataset_info['processed_path']), 'data.yaml')
            ]
            for path in alternate_paths:
                if os.path.exists(path):
                    self.dataset_yaml = path
                    break
    
    def run(self):
        """验证线程的主运行方法"""
        try:
            # 检查 dataset_yaml 是否存在
            if not hasattr(self, 'dataset_yaml') or not os.path.exists(self.dataset_yaml):
                raise FileNotFoundError(f"找不到数据集配置文件 data.yaml。请确保文件存在于数据集目录中。")

            # 加载模型
            model = YOLO(self.config['weights_path'])
            
            # 验证配置
            val_args = dict(
                data=self.dataset_yaml,  # 数据集配置文件
                batch=self.config['batch_size'],
                device=self.config['device'],
                conf=self.config['conf_thresh'],
                iou=self.config['iou_thresh'],
                half=self.config['half'],
                plots=True,  # 确保生成评估图表
                save_json=False,
                save_hybrid=False,
                save_conf=True,
                project='runs/val',  # 指定保存目录
                name='exp'  # 实验名称
            )
            
            print(f"Using dataset config: {self.dataset_yaml}")
            
            # 运行验证
            results = model.val(**val_args)
            
            # 获取结果目录 - 使用新的方式
            self.results_dir = str(results.save_dir) if hasattr(results, 'save_dir') else 'runs/val/exp'
            
            # 处理验证结果
            metrics = {}
            if hasattr(results, 'results_dict'):
                metrics = results.results_dict
            elif isinstance(results, dict):
                metrics = results
            
            # 打印完整的指标信息，用于调试
            print("Validation metrics:", metrics)
            
            # 确保包含所需的指标
            if not any(key in metrics for key in ['mAP50', 'metrics/mAP50(B)']):
                print("Warning: mAP50 metrics not found in results")
                # 尝试从其他属性获取指标
                if hasattr(results, 'box'):
                    metrics.update(results.box.metrics.results_dict)
                
            # 发送结果信号
            self.result_ready.emit(metrics)
            
        except Exception as e:
            error_msg = f"验证过程出错: {str(e)}"
            print(error_msg)
            import traceback
            traceback.print_exc()
            self.error_occurred.emit(error_msg)
    
    def _init_model(self):
        """初始化模型"""
        try:
            if self.config['model_type'] == "YOLOv8":
                from ultralytics import YOLO
                model = YOLO(self.config['weights_path'])
                model.model.eval()
                
                # 检查是否可以使用 CUDA
                if self.config['device'] == 'cuda' and torch.cuda.is_available():
                    model.model.to(self.config['device'])
                    if self.config['half']:
                        model.model.half()  # 只在 CUDA 可用时启用半精度
                else:
                    # 如果没有 CUDA，使用 CPU
                    self.config['device'] = 'cpu'
                    self.config['half'] = False  # CPU 模式下禁用半精度
                    model.model.to(self.config['device'])
                
                return model
            else:
                raise NotImplementedError(f"不支持的模型类型: {self.config['model_type']}")
            
        except Exception as e:
            raise Exception(f"模型初始化失败: {str(e)}")
            
    def _validate(self, model):
        """执行验证过程"""
        split_dir = self._get_split_dir()
        temp_pred_dir = self._create_temp_dir()
        
        image_files = self._get_image_files(split_dir)
        total_images = len(image_files)
        
        metrics = self._init_metrics()
        
        with torch.no_grad():
            for i, img_file in enumerate(image_files):
                if not self._is_running:
                    break
                    
                try:
                    metrics = self._process_single_image(
                        model, img_file, split_dir, temp_pred_dir, metrics
                    )
                    self._update_progress(i + 1, total_images)
                except Exception as e:
                    self.error_occurred.emit(f"处理图片 {img_file} 时发生错误: {str(e)}")
                    continue
                    
        return self._calculate_final_metrics(metrics, total_images)
    
    def _get_split_dir(self):
        """获取数据集分割目录"""
        split_dir = os.path.join(
            self.dataset_info['processed_path'], 
            self.config['current_split'], 
            'images'
        )
        if not os.path.exists(split_dir):
            split_dir = os.path.join(
                self.dataset_info['processed_path'], 
                'images', 
                self.config['current_split']
            )
        return split_dir
        
    def _create_temp_dir(self):
        """创建临时预测结果目录"""
        temp_pred_dir = os.path.join(
            os.path.dirname(self.dataset_info['processed_path']), 
            'temp_predictions'
        )
        os.makedirs(temp_pred_dir, exist_ok=True)
        return temp_pred_dir
        
    def _get_image_files(self, split_dir):
        """获取图片文件列表"""
        return [
            f for f in os.listdir(split_dir) 
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ]
        
    def _init_metrics(self):
        """初始化性能指标"""
        return {
            'inference_time': [],
            'total_predictions': 0,
            'correct_predictions': 0,
            'false_positives': 0,
            'false_negatives': 0
        }
        
    def _process_single_image(self, model, img_file, split_dir, temp_pred_dir, metrics):
        """处理单张图片"""
        try:
            start_time = time.time()
            
            print(f"\nProcessing image: {img_file}")
            print(f"Confidence threshold: {self.config['conf_thresh']}")
            print(f"IOU threshold: {self.config['iou_thresh']}")
            
            img_path = os.path.join(split_dir, img_file)
            print(f"Image path: {img_path}")
            
            results = model(
                img_path, 
                conf=self.config['conf_thresh'],
                iou=self.config['iou_thresh']
            )
            
            print(f"Detection results: {results}")
            print(f"Number of detections: {len(results[0].boxes) if results and len(results) > 0 else 0}")
            
            metrics['inference_time'].append(time.time() - start_time)
            
            pred_label_path = os.path.join(
                temp_pred_dir, 
                os.path.splitext(img_file)[0] + '_pred.txt'
            )
            
            self._save_predictions(results, pred_label_path)
            self.prediction_ready.emit(img_file, pred_label_path)
            
            return metrics
            
        except Exception as e:
            print(f"Error processing image {img_file}: {str(e)}")
            raise
        
    def _save_predictions(self, results, pred_label_path):
        """保存预测结果"""
        with open(pred_label_path, 'w') as f:
            for r in results[0].boxes.data:
                cls, x, y, w, h, conf = r
                f.write(f"{int(cls)} {x} {y} {w} {h}\n")
                
    def _update_progress(self, current, total):
        """更新进度"""
        progress = int(current / total * 100)
        self.progress_updated.emit(progress)
        
    def _calculate_final_metrics(self, metrics, total_images):
        """计算最终指标"""
        try:
            # 从YOLO输出中提取时间信息
            inference_times = metrics.get('inference_time', [])
            preprocess_times = metrics.get('preprocess_time', [])
            postprocess_times = metrics.get('postprocess_time', [])
            
            # 计算平均时间
            avg_inference = np.mean(inference_times) if inference_times else 0
            avg_preprocess = np.mean(preprocess_times) if preprocess_times else 0
            avg_postprocess = np.mean(postprocess_times) if postprocess_times else 0
            
            # 获取模型信息（如果可用）
            model_info = getattr(self.model, 'model_info', {})
            
            final_metrics = {
                # 性能统计
                'inference_time': avg_inference,
                'inference': avg_inference,
                'preprocess': avg_preprocess,    
                'postprocess': avg_postprocess,  
                'loss': avg_postprocess,
                'fps': 1.0 / (avg_inference + avg_preprocess + avg_postprocess) if (avg_inference + avg_preprocess + avg_postprocess) > 0 else 0,
                
                # 模型信息
                'params': model_info.get('params', 0),          # 模型参数量
                'gflops': model_info.get('gflops', 0.0),       # 计算量
                'model_type': model_info.get('type', 'YOLOv8'),# 模型类型
                'size': model_info.get('size', '640x640'),     # 输入尺寸
                
                # 评估指标
                'total_images': total_images,
                'mAP50': 0.0,
                'mAP50-95': 0.0,
                'precision': 0.0,
                'recall': 0.0,
                'f1': 0.0
            }
            
            return final_metrics
            
        except Exception as e:
            print(f"计算指标时发生错误: {str(e)}")
            # 发生错误时返回默认值
            return {
                # 性能统计
                'inference_time': 0,
                'inference': 0,
                'preprocess': 0,
                'postprocess': 0,
                'loss': 0,
                'fps': 0,
                
                # 模型信息
                'params': 0,
                'gflops': 0.0,
                'model_type': 'YOLOv8',
                'size': '640x640',
                
                # 评估指标
                'total_images': total_images,
                'mAP50': 0.0,
                'mAP50-95': 0.0,
                'precision': 0.0,
                'recall': 0.0,
                'f1': 0.0
            }
    
    def stop(self):
        """停止验证进程"""
        self._is_running = False 
    
    def cleanup(self):
        """清理临时预测文件"""
        temp_pred_dir = os.path.join(
            os.path.dirname(self.dataset_info['processed_path']), 
            'temp_predictions'
        )
        if os.path.exists(temp_pred_dir):
            shutil.rmtree(temp_pred_dir)