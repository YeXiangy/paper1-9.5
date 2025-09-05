"""
Training模块 - 简化版
"""

# 从当前包导入核心模块
from .trainer import FixedThreeStageProgressiveTrainer

# 从简化的损失函数模块导入
from .simplified_loss_functions import (
    FocalLoss,
    OptimalLossCombination,
)

# 定义要导出的模块
__all__ = [
    'FixedThreeStageProgressiveTrainer',
    'FocalLoss',
    'OptimalLossCombination',
]

# 版本信息
__version__ = '3.0.0-Final'
__description__ = 'Training components for PG-MSAC-Net - Final Fix'