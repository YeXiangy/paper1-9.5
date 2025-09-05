#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
高级优化技巧 - 用于进一步提升CWRU数据集性能
"""

import torch
import torch.nn as nn
import numpy as np

class AdvancedOptimizations:
    """高级优化技巧集合"""
    
    @staticmethod
    def cosine_annealing_with_warmup(optimizer, current_epoch, warmup_epochs=5, 
                                     max_epochs=150, eta_min=1e-6):
        """
        余弦退火 + 热身策略
        """
        if current_epoch < warmup_epochs:
            # 热身阶段：线性增长
            lr = eta_min + (optimizer.param_groups[0]['initial_lr'] - eta_min) * \
                 (current_epoch / warmup_epochs)
        else:
            # 余弦退火阶段
            progress = (current_epoch - warmup_epochs) / (max_epochs - warmup_epochs)
            lr = eta_min + (optimizer.param_groups[0]['initial_lr'] - eta_min) * \
                 (1 + np.cos(np.pi * progress)) / 2
        
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        return lr
    
    @staticmethod
    def mixup_data(x, y, alpha=0.2):
        """
        Mixup数据增强
        """
        if alpha > 0:
            lam = np.random.beta(alpha, alpha)
        else:
            lam = 1
        
        batch_size = x.size()[0]
        index = torch.randperm(batch_size).to(x.device)
        
        mixed_x = lam * x + (1 - lam) * x[index, :]
        y_a, y_b = y, y[index]
        
        return mixed_x, y_a, y_b, lam
    
    @staticmethod
    def label_smoothing(targets, num_classes, smoothing=0.1):
        """
        标签平滑
        """
        assert 0 <= smoothing < 1
        
        with torch.no_grad():
            targets = targets * (1.0 - smoothing) + smoothing / num_classes
            
        return targets
    
    @staticmethod
    def gradient_clipping(model, max_norm=1.0):
        """
        梯度裁剪
        """
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    
    @staticmethod
    def exponential_moving_average(model, ema_model, decay=0.999):
        """
        指数移动平均
        """
        with torch.no_grad():
            for param, ema_param in zip(model.parameters(), ema_model.parameters()):
                ema_param.data.mul_(decay).add_(param.data, alpha=1 - decay)