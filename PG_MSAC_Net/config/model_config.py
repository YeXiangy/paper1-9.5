"""
模型配置模块
包含PG-MSAC-Net的所有模型组件配置
"""

from dataclasses import dataclass
from typing import List, Tuple
import torch


@dataclass
class MPIEConfig:
    """物理不变特征编码器配置"""
    input_dim: int = 20
    output_dim: int = 23
    use_physics_constraint: bool = True
    rotation_freq_range: tuple = (10, 50)
    kurtosis_threshold: float = 3.0


@dataclass
class AMSCNNConfig:
    """自适应多尺度CNN配置"""
    conv_channels: list = None
    kernel_sizes: list = None
    scale_channels: int = 32
    dropout_rate: float = 0.3
    multi_scale_factors: list = None
    
    def __post_init__(self):
        if self.conv_channels is None:
            self.conv_channels = [128, 256]
        if self.kernel_sizes is None:
            self.kernel_sizes = [3, 7, 15]
        if self.multi_scale_factors is None:
            self.multi_scale_factors = [1, 2, 4]


@dataclass
class MSGDAConfig:
    """多尺度梯度域适应配置"""
    domain_weight: float = 0.7
    consistency_weight: float = 0.15
    separation_weight: float = 0.2
    num_kernels: int = 5


class UniversalConfig:
    """统一配置容器"""
    def __init__(self, data_path: str = '', dataset_type: str = 'unknown', **kwargs):
        self.data_path = data_path
        self.dataset_type = dataset_type
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.seed = 42
        self.save_dir = './checkpoints'
        self.results_dir = './results'
        
        # 初始化模型配置
        self.mpie = MPIEConfig()
        self.amscnn = AMSCNNConfig()
        self.msgda = MSGDAConfig()
        
        # 设置其他属性
        for key, value in kwargs.items():
            setattr(self, key, value)
    
    def print_config(self):
        """打印配置信息"""
        print("=" * 60)
        print("PG-MSAC-Net Configuration")
        print("=" * 60)
        if hasattr(self, 'data') and hasattr(self, 'training'):
            print(f"Model: PG_MSAC_Net")
            print(f"Dataset: {self.data.dataset_name}")
            print(f"Cross-domain: {self.data.cross_domain_info}")
            print(f"Classes: {self.data.num_classes}")
            print(f"Device: {self.device}")
            print(f"MPIE Output Dim: {self.mpie.output_dim}")
            print(f"AMSCNN Dropout: {self.amscnn.dropout_rate}")
            print(f"MSGDA Domain Weight: {self.msgda.domain_weight}")
        print("=" * 60)