import torch.optim as optim
from torch.optim.lr_scheduler import StepLR, ExponentialLR, CosineAnnealingLR

class OptimizationManager:
    def __init__(self):
        self.optimizer = None
        self.scheduler = None
        self.settings = {}

    def update_settings(self, batch_size, iterations, epochs, learning_rate, optimizer_type, lr_schedule_type, **kwargs):
        self.settings = {
            'batch_size': batch_size,
            'iterations': iterations,
            'epochs': epochs,
            'learning_rate': learning_rate,
            'optimizer_type': optimizer_type,
            'lr_schedule_type': lr_schedule_type,
            **kwargs
        }

    def create_optimizer(self, model_parameters):
        lr = self.settings['learning_rate']
        if self.settings['optimizer_type'] == 'SGD':
            self.optimizer = optim.SGD(model_parameters, lr=lr, momentum=0.9)
        elif self.settings['optimizer_type'] == 'Adam':
            self.optimizer = optim.Adam(model_parameters, lr=lr)
        elif self.settings['optimizer_type'] == 'RMSprop':
            self.optimizer = optim.RMSprop(model_parameters, lr=lr)
        else:
            raise ValueError(f"Unsupported optimizer: {self.settings['optimizer_type']}")

    def create_lr_scheduler(self):
        if self.settings['lr_schedule_type'] == 'Step Decay':
            step_size = self.settings.get('step_decay_step', 10)
            gamma = self.settings.get('step_decay_rate', 0.1)
            self.scheduler = StepLR(self.optimizer, step_size=step_size, gamma=gamma)
        elif self.settings['lr_schedule_type'] == 'Exponential Decay':
            gamma = self.settings.get('exp_decay_rate', 0.95)
            self.scheduler = ExponentialLR(self.optimizer, gamma=gamma)
        elif self.settings['lr_schedule_type'] == 'Cosine Annealing':
            T_max = self.settings['epochs']
            self.scheduler = CosineAnnealingLR(self.optimizer, T_max=T_max)
        elif self.settings['lr_schedule_type'] == '固定':
            self.scheduler = None
        else:
            raise ValueError(f"Unsupported learning rate schedule: {self.settings['lr_schedule_type']}")

    def step_scheduler(self):
        if self.scheduler:
            self.scheduler.step()

    def get_current_lr(self):
        return self.optimizer.param_groups[0]['lr']

    def apply_warmup(self, current_step):
        if 'warmup_steps' in self.settings and 'warmup_start' in self.settings:
            warmup_steps = self.settings['warmup_steps']
            warmup_start = self.settings['warmup_start']
            if current_step < warmup_steps:
                lr_scale = min(1., float(current_step + 1) / warmup_steps)
                for pg in self.optimizer.param_groups:
                    pg['lr'] = warmup_start + lr_scale * (self.settings['learning_rate'] - warmup_start)

    def get_batch_size(self):
        return self.settings['batch_size']

    def get_epochs(self):
        return self.settings['epochs']

    def get_iterations(self):
        return self.settings['iterations']
