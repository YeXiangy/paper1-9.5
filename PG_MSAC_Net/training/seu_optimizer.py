"""
SEU数据集专用优化策略
针对复合故障和复杂工况变化的特殊训练方案
"""

import torch
import torch.nn.functional as F
from typing import Dict, Any, Optional
import numpy as np

class SEUSpecificOptimizer:
    """
    SEU数据集专用优化器
    实现复合故障增强和域适应权重调整
    """
    
    def __init__(self, base_trainer, enhanced_weights: Dict[str, float] = None):
        """
        Args:
            base_trainer: 基础训练器
            enhanced_weights: 增强权重配置
        """
        self.base_trainer = base_trainer
        
        # SEU专用权重配置
        self.enhanced_weights = enhanced_weights or {
            'composite_fault_weight': 2.0,      # 复合故障权重
            'domain_adaptation_weight': 1.5,    # 域适应权重  
            'physics_constraint_weight': 1.2,   # 物理约束权重
            'feature_separation_weight': 1.3    # 特征分离权重
        }
        
        # 复合故障类别映射（基于SEU数据集定义）
        self.composite_class_map = {
            'health': 0,
            'ball': 1, 
            'inner': 2,
            'outer': 3,
            'comb': 4  # 复合故障：内外圈同时故障
        }
        
    def apply_seu_enhancement(self, loss_components: Dict[str, torch.Tensor], 
                            targets: torch.Tensor, 
                            dataset_name: str) -> torch.Tensor:
        """
        应用SEU数据集专用增强
        
        Args:
            loss_components: 损失组件字典
            targets: 目标标签
            dataset_name: 数据集名称
            
        Returns:
            enhanced_loss: 增强后的损失
        """
        if 'seu' not in dataset_name.lower():
            # 非SEU数据集，返回原始损失
            return sum(loss_components.values())
            
        enhanced_loss = torch.tensor(0.0, device=targets.device, dtype=torch.float32)
        
        # 1. 基础损失组件
        for component_name, loss_value in loss_components.items():
            if component_name == 'classification':
                enhanced_loss += loss_value
            elif component_name == 'domain_adaptation':
                # SEU数据集域适应权重增强
                enhanced_loss += loss_value * self.enhanced_weights['domain_adaptation_weight']
            elif component_name == 'physics_constraints':
                # 物理约束权重增强
                enhanced_loss += loss_value * self.enhanced_weights['physics_constraint_weight']
            else:
                enhanced_loss += loss_value
                
        # 2. 复合故障特殊处理
        composite_enhancement = self._compute_composite_fault_enhancement(
            loss_components.get('classification', torch.tensor(0.0)), 
            targets
        )
        enhanced_loss += composite_enhancement
        
        # 3. 特征分离增强
        separation_enhancement = self._compute_feature_separation_enhancement(targets)
        enhanced_loss += separation_enhancement
        
        return enhanced_loss
    
    def _compute_composite_fault_enhancement(self, classification_loss: torch.Tensor, 
                                           targets: torch.Tensor) -> torch.Tensor:
        """
        计算复合故障增强损失
        
        复合故障（comb）与单一故障（outer）容易混淆，需要特殊处理
        """
        if targets.numel() == 0:
            return torch.tensor(0.0, device=targets.device)
            
        # 找到复合故障样本
        composite_mask = (targets == self.composite_class_map['comb'])
        outer_mask = (targets == self.composite_class_map['outer'])
        
        enhancement_loss = torch.tensor(0.0, device=targets.device, dtype=torch.float32)
        
        if composite_mask.sum() > 0:
            # 复合故障样本的分类损失增强
            composite_weight = self.enhanced_weights['composite_fault_weight']
            composite_penalty = classification_loss * (composite_weight - 1.0)
            enhancement_loss += composite_penalty
            
        # 如果同时存在outer和comb故障，增加区分度损失
        if composite_mask.sum() > 0 and outer_mask.sum() > 0:
            separation_penalty = self._compute_class_separation_penalty(composite_mask, outer_mask)
            enhancement_loss += separation_penalty
            
        return enhancement_loss
    
    def _compute_class_separation_penalty(self, composite_mask: torch.Tensor, 
                                        outer_mask: torch.Tensor) -> torch.Tensor:
        """
        计算类别分离惩罚项
        增强复合故障和外圈故障的区分度
        """
        # 这里可以基于特征距离计算分离度
        # 简化实现：基于类别不平衡的惩罚
        composite_count = composite_mask.sum().float()
        outer_count = outer_mask.sum().float()
        
        if composite_count > 0 and outer_count > 0:
            # 类别不平衡惩罚
            balance_ratio = torch.min(composite_count, outer_count) / torch.max(composite_count, outer_count)
            separation_penalty = (1.0 - balance_ratio) * 0.1  # 小的惩罚项
            return separation_penalty
            
        return torch.tensor(0.0, device=composite_mask.device)
    
    def _compute_feature_separation_enhancement(self, targets: torch.Tensor) -> torch.Tensor:
        """
        计算特征分离增强损失
        基于类别分布的熵正则化
        """
        if targets.numel() == 0:
            return torch.tensor(0.0, device=targets.device)
            
        # 计算类别分布
        unique_classes = torch.unique(targets)
        if len(unique_classes) <= 1:
            return torch.tensor(0.0, device=targets.device)
            
        class_counts = torch.zeros(len(unique_classes), device=targets.device)
        for i, cls in enumerate(unique_classes):
            class_counts[i] = (targets == cls).sum().float()
            
        # 归一化得到概率分布
        class_probs = class_counts / targets.numel()
        
        # 计算熵（熵越大，分布越均匀，分离度越好）
        entropy = -torch.sum(class_probs * torch.log(class_probs + 1e-8))
        max_entropy = torch.log(torch.tensor(len(unique_classes), dtype=torch.float32))
        
        # 熵正则化：鼓励更均匀的类别分布
        entropy_ratio = entropy / max_entropy
        separation_enhancement = (1.0 - entropy_ratio) * self.enhanced_weights['feature_separation_weight'] * 0.1
        
        return separation_enhancement
    
    def adjust_learning_rate_for_seu(self, optimizer, epoch: int, total_epochs: int):
        """
        为SEU数据集调整学习率策略
        复合故障学习需要更细致的学习率调度
        """
        # SEU专用学习率调度：前期稍快，后期更细致
        if epoch < total_epochs * 0.3:
            # 前30%：正常学习率
            lr_factor = 1.0
        elif epoch < total_epochs * 0.7:
            # 中间40%：降低学习率，精细调整
            lr_factor = 0.5
        else:
            # 后30%：更低学习率，微调
            lr_factor = 0.1
            
        # 应用学习率调整
        base_lr = optimizer.param_groups[0].get('initial_lr', optimizer.param_groups[0]['lr'])
        new_lr = base_lr * lr_factor
        
        for param_group in optimizer.param_groups:
            param_group['lr'] = new_lr
            
        return new_lr
    
    def get_seu_training_config(self) -> Dict[str, Any]:
        """
        获取SEU数据集专用训练配置
        """
        return {
            'enhanced_weights': self.enhanced_weights,
            'composite_class_map': self.composite_class_map,
            'training_strategy': {
                'focus_on_composite_faults': True,
                'enhanced_domain_adaptation': True,
                'adaptive_learning_rate': True,
                'feature_separation_regularization': True
            }
        }

class SEUDataAugmentation:
    """
    SEU数据集专用数据增强策略
    针对复合故障的数据平衡和增强
    """
    
    def __init__(self, composite_augment_factor: float = 2.0):
        """
        Args:
            composite_augment_factor: 复合故障增强倍数
        """
        self.composite_augment_factor = composite_augment_factor
        
    def augment_composite_samples(self, signals: torch.Tensor, 
                                 labels: torch.Tensor) -> tuple:
        """
        增强复合故障样本
        
        策略：
        1. 对复合故障样本进行轻微噪声增强
        2. 时域平移增强
        3. 幅值缩放增强
        """
        augmented_signals = []
        augmented_labels = []
        
        for i in range(signals.size(0)):
            signal = signals[i]
            label = labels[i]
            
            augmented_signals.append(signal)
            augmented_labels.append(label)
            
            # 如果是复合故障（comb = 4），进行增强
            if label.item() == 4:
                # 1. 噪声增强
                noise_factor = 0.02
                noisy_signal = signal + torch.randn_like(signal) * noise_factor * torch.std(signal)
                augmented_signals.append(noisy_signal)
                augmented_labels.append(label)
                
                # 2. 幅值缩放增强
                scale_factor = 0.9 + 0.2 * torch.rand(1).item()  # 0.9-1.1倍缩放
                scaled_signal = signal * scale_factor
                augmented_signals.append(scaled_signal)
                augmented_labels.append(label)
                
        return torch.stack(augmented_signals), torch.stack(augmented_labels)