"""
Simplified Configuration System for PG-MSAC-Net - 清理版
移除冗余配置，保持核心功能
"""

import torch
import os
from dataclasses import dataclass, field
from typing import List, Dict, Any


@dataclass
class MPIEConfig:
    """MPIE配置 - 物理不变特征版"""
    # 物理不变特征维度配置
    physics_invariant_dim: int = 23     # 23维物理不变特征（包含复合故障特征）
    output_dim: int = 23                # 输出维度调整至23维
    
    # 向后兼容的维度配置
    time_features_dim: int = 8
    freq_features_dim: int = 12
    tf_features_dim: int = 5
    time_hidden_dim: int = 16           # 减小隐藏层维度
    freq_hidden_dim: int = 16
    tf_hidden_dim: int = 16
    
    # 信号处理参数
    sample_length: int = 1024
    sample_rate: int = 12000
    
    # 网络参数
    activation: str = 'relu'
    dropout_rate: float = 0.1           # 降低dropout率


@dataclass
class AMSCNNConfig:
    """AMSCNN配置 - 适配20维物理特征"""
    kernel_sizes: List[int] = field(default_factory=lambda: [3, 7, 15, 31])
    scale_channels: int = 64            # 减小通道数
    conv_channels: List[int] = field(default_factory=lambda: [32, 64, 128, 256])  # 减小卷积通道
    pool_size: int = 2
    dropout_rate: float = 0.3           # 降低dropout率
    physical_modulation_dim: int = 128  # 适配20维物理特征，减小调制维度


@dataclass
class MSGDAConfig:
    """MSGDA配置 - 【基于消融实验优化】"""
    mmd_sigma: float = 2.0
    domain_adaptation_weight: float = 0.7  # 修改：固定域适应权重为0.7，避免渐进式效果不佳
    lambda_kmmd: float = 0.8
    lambda_adv: float = 0.5
    # ======================= 优化后的超参数 =======================
    lambda_consistency: float = 0.15  # 物理信息一致性损失的权重
    lambda_separation: float = 0.2    # 新增：类别分离损失权重（实验验证+3.51%）
    # =================================================================


class UniversalConfig:
    """通用配置类 - 简化版"""

    def __init__(self, data_path: str = None, dataset_type: str = None, **kwargs):
        self.project_name = "PG_MSAC_Net"
        self.model_name = "PG_MSAC_Net"
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.seed = 42

        self.data_path = data_path
        self.dataset_type = dataset_type

        # 模型架构配置
        self.mpie = MPIEConfig()
        self.amscnn = AMSCNNConfig()
        self.msgda = MSGDAConfig()

        # 应用自定义参数
        self._apply_custom_params(**kwargs)

        # 路径配置
        self.base_dir = os.getcwd()
        self.results_dir = os.path.join(self.base_dir, 'results')
        os.makedirs(self.results_dir, exist_ok=True)

        # 将训练参数附加到UniversalConfig实例上，以便trainer访问
        # 这部分逻辑在您的main.py中处理，这里只是确保配置对象能接收
        if 'training' in kwargs:
            self.training = kwargs['training']

    def _apply_custom_params(self, **kwargs):
        """应用自定义参数"""
        for key, value in kwargs.items():
            if hasattr(self.mpie, key):
                setattr(self.mpie, key, value)
            elif hasattr(self.amscnn, key):
                setattr(self.amscnn, key, value)
            elif hasattr(self.msgda, key):
                setattr(self.msgda, key, value)

    def print_config(self):
        """打印配置信息"""
        print("=" * 60)
        print(f"PG-MSAC-Net Configuration")
        print("=" * 60)
        print(f"Model: {self.model_name}")
        if hasattr(self, 'data'):
            print(f"Dataset: {self.data.dataset_name}")
            print(f"Cross-domain: {self.data.cross_domain_info}")
            print(f"Classes: {self.data.num_classes}")
        print(f"Device: {self.device}")
        print(f"MPIE Output Dim: {self.mpie.output_dim}")
        print(f"AMSCNN Dropout: {self.amscnn.dropout_rate}")
        print(f"MSGDA Domain Weight: {self.msgda.domain_adaptation_weight}")
        print(f"MSGDA Consistency Weight: {self.msgda.lambda_consistency}")
        print(f"Separation Loss Weight: {self.msgda.lambda_separation}")
        print("=" * 60)