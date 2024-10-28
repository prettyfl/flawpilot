# 训练日志管理器
import logging
import os
from datetime import datetime
import json
import torch

class TrainingLogger:
    def __init__(self, log_dir='logs'):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        
        # 创建新的训练会话日志文件
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.session_dir = os.path.join(log_dir, f'session_{timestamp}')
        os.makedirs(self.session_dir, exist_ok=True)
        
        # 设置文件处理器
        self.setup_loggers()
        
        # 训练状态跟踪
        self.current_epoch = 0
        self.best_metrics = {}
        self.training_history = []

    def setup_loggers(self):
        # 主日志记录器
        self.main_logger = logging.getLogger('training')
        self.main_logger.setLevel(logging.INFO)
        
        # 训练日志文件
        train_log = os.path.join(self.session_dir, 'training.log')
        file_handler = logging.FileHandler(train_log)
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)
        self.main_logger.addHandler(file_handler)
        
        # 错误日志文件
        error_log = os.path.join(self.session_dir, 'error.log')
        error_handler = logging.FileHandler(error_log)
        error_handler.setLevel(logging.ERROR)
        error_handler.setFormatter(formatter)
        self.main_logger.addHandler(error_handler)

    def log_training_state(self, epoch, metrics):
        self.current_epoch = epoch
        self.training_history.append({
            'epoch': epoch,
            **metrics
        })
        
        # 记录到日志文件
        self.main_logger.info(f"Epoch {epoch} - {json.dumps(metrics)}")
        
        # 保存训练历史
        history_file = os.path.join(self.session_dir, 'training_history.json')
        with open(history_file, 'w') as f:
            json.dump(self.training_history, f, indent=2)

    def log_error(self, error_msg, exception=None):
        self.main_logger.error(f"{error_msg}", exc_info=exception)

    def save_checkpoint(self, model_state, optimizer_state):
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state': model_state,
            'optimizer_state': optimizer_state,
            'training_history': self.training_history
        }
        
        checkpoint_path = os.path.join(
            self.session_dir, 
            f'checkpoint_epoch_{self.current_epoch}.pt'
        )
        
        try:
            torch.save(checkpoint, checkpoint_path)
            self.main_logger.info(f"Saved checkpoint for epoch {self.current_epoch}")
        except Exception as e:
            self.log_error("Failed to save checkpoint", e)

    def load_latest_checkpoint(self):
        checkpoints = [f for f in os.listdir(self.session_dir) if f.startswith('checkpoint')]
        if not checkpoints:
            return None
            
        latest_checkpoint = max(checkpoints, key=lambda x: int(x.split('_')[-1].split('.')[0]))
        checkpoint_path = os.path.join(self.session_dir, latest_checkpoint)
        
        try:
            checkpoint = torch.load(checkpoint_path)
            self.current_epoch = checkpoint['epoch']
            self.training_history = checkpoint['training_history']
            return checkpoint
        except Exception as e:
            self.log_error(f"Failed to load checkpoint {checkpoint_path}", e)
            return None
