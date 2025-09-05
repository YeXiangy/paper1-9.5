#!/usr/bin/env python
"""
Optimized PG-MSAC-Net 主程序 - [最终完整版]
- 已集成CWRU和Ottawa数据集，并保留所有原有数据集配置
"""

import os
import sys
import time
import random
import numpy as np
import torch
import warnings
from dataclasses import dataclass, field
from typing import List, Dict, Any

# 修复：明确导入 DataLoader
from torch.utils.data import DataLoader

warnings.filterwarnings('ignore')
os.environ['PYTHONWARNINGS'] = 'ignore'

# PyTorch优化设置
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.enabled = True

if torch.cuda.is_available():
    torch.cuda.empty_cache()

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# ====================================================================================
#                                  【 核心实验配置区 】
# ====================================================================================

# --- 1. 多任务配置 - 保留所有原始配置并新增 ---

# JNU跨转速实验任务配置
JNU_CROSS_SPEED_TASKS = {
    'JNU_800_TO_600': (800, 600, "JNU 800rpm -> 600rpm"),
    'JNU_800_TO_1000': (800, 1000, "JNU 800rpm -> 1000rpm"),
    'JNU_600_TO_800': (600, 800, "JNU 600rpm -> 800rpm"),
    'JNU_600_TO_1000': (600, 1000, "JNU 600rpm -> 1000rpm"),
    'JNU_1000_TO_800': (1000, 800, "JNU 1000rpm -> 800rpm"),
    'JNU_1000_TO_600': (1000, 600, "JNU 1000rpm -> 600rpm"),
}

# SEU跨工况实验任务配置
SEU_CROSS_CONDITION_TASKS = {
    'SEU_20HZ0V_TO_30HZ2V': ('20', '30', '0', '2', "SEU 20Hz-0V -> 30Hz-2V"),
    'SEU_30HZ2V_TO_20HZ0V': ('30', '20', '2', '0', "SEU 30Hz-2V -> 20Hz-0V"),
}

# PU实验任务配置
PU_TASK_CONFIGS = {
    'PU_SPEED_15_TO_09': ('N15_M07_F10', 'N09_M07_F10', "PU 1500rpm -> 900rpm"),
    'PU_SPEED_09_TO_15': ('N09_M07_F10', 'N15_M07_F10', "PU 900rpm -> 1500rpm"),
    'PU_TORQUE_07_TO_01': ('N15_M07_F10', 'N15_M01_F10', "PU 0.7Nm -> 0.1Nm"),
    'PU_TORQUE_01_TO_07': ('N15_M01_F10', 'N15_M07_F10', "PU 0.1Nm -> 0.7Nm"),
    'PU_FORCE_10_TO_04': ('N15_M07_F10', 'N15_M07_F04', "PU 1000N -> 400N"),
    'PU_FORCE_04_TO_10': ('N15_M07_F04', 'N15_M07_F10', "PU 400N -> 1000N"),
}

# 新增：CWRU跨负载实验任务配置
CWRU_CROSS_LOAD_TASKS = {
    'CWRU_0HP_TO_3HP': (['0'], ['3'], "CWRU 0hp -> 3hp"),
    'CWRU_1HP_TO_2HP': (['1'], ['2'], "CWRU 1hp -> 2hp"),
    'CWRU_0HP_TO_2HP': (['0'], ['2'], "CWRU 0hp -> 2hp"),
    'CWRU_ALL_TO_3HP': (['0', '1', '2'], ['3'], "CWRU 0,1,2hp -> 3hp"),
}

# OTTAWA数据集完整跨域实验配置
OTTAWA_CROSS_CONDITION_TASKS = {
    # ========================================================================
    # 类别一: 单源域 -> 单目标域 (共12个任务)
    # 目的: 测试模型从一个特定工况到另一个特定工况的迁移能力。
    # ========================================================================
    'OTTAWA_A_TO_B': (['A'], ['B'], "Ottawa Condition A -> B"),
    'OTTAWA_A_TO_C': (['A'], ['C'], "Ottawa Condition A -> C"),
    'OTTAWA_A_TO_D': (['A'], ['D'], "Ottawa Condition A -> D"),

    'OTTAWA_B_TO_A': (['B'], ['A'], "Ottawa Condition B -> A"),
    'OTTAWA_B_TO_C': (['B'], ['C'], "Ottawa Condition B -> C"),
    'OTTAWA_B_TO_D': (['B'], ['D'], "Ottawa Condition B -> D"),

    'OTTAWA_C_TO_A': (['C'], ['A'], "Ottawa Condition C -> A"),
    'OTTAWA_C_TO_B': (['C'], ['B'], "Ottawa Condition C -> B"),
    'OTTAWA_C_TO_D': (['C'], ['D'], "Ottawa Condition C -> D"),

    'OTTAWA_D_TO_A': (['D'], ['A'], "Ottawa Condition D -> A"),
    'OTTAWA_D_TO_B': (['D'], ['B'], "Ottawa Condition D -> B"),
    'OTTAWA_D_TO_C': (['D'], ['C'], "Ottawa Condition D -> C"),

    # ========================================================================
    # 类别二: 多源域 -> 单目标域 (共4个任务)
    # 目的: 测试模型利用多个已知工况数据对单一未知工况的泛化能力 (Leave-One-Out)。
    # ========================================================================
    'OTTAWA_ABC_TO_D': (['A', 'B', 'C'], ['D'], "Ottawa Condition A,B,C -> D"),
    'OTTAWA_ABD_TO_C': (['A', 'B', 'D'], ['C'], "Ottawa Condition A,B,D -> C"),
    'OTTAWA_ACD_TO_B': (['A', 'C', 'D'], ['B'], "Ottawa Condition A,C,D -> B"),
    'OTTAWA_BCD_TO_A': (['B', 'C', 'D'], ['A'], "Ottawa Condition B,C,D -> A"),

    # ========================================================================
    # 类别三: 多源域 -> 多目标域 (共3个任务)
    # 目的: 测试模型在源域和目标域均为混合工况下的复杂迁移能力。
    # ========================================================================
    'OTTAWA_AB_TO_CD': (['A', 'B'], ['C', 'D'], "Ottawa Condition A,B -> C,D"),
    'OTTAWA_AC_TO_BD': (['A', 'C'], ['B', 'D'], "Ottawa Condition A,C -> B,D"),
    'OTTAWA_AD_TO_BC': (['A', 'D'], ['B', 'C'], "Ottawa Condition A,D -> B,C"),
}

# 新增：PUT跨负载实验任务配置
PUT_CROSS_LOAD_TASKS = {
    'PUT_D1_TO_D2': ('D1', 'D2', "PUT 0N负载 -> 1800N负载"),
    'PUT_D2_TO_D1': ('D2', 'D1', "PUT 1800N负载 -> 0N负载"),
}

# 现在您只需要修改这一行即可切换不同的实验任务  
EXPERIMENT_TASK = 'CWRU_0HP_TO_3HP'  # 切换回JNU数据集，PUT集成完成

# --- 2. 数据集路径 ---
JNU_DATA_PATH = r'C:\Users\33075\Desktop\Paper_1\PG_MSAC_Net\data\JNU'
SEU_DATA_PATH = r'C:\Users\33075\Desktop\Paper_1\PG_MSAC_Net\data\SEU\gearbox\bearingset'
PU_DATA_PATH = r'C:\Users\33075\Desktop\Paper_1\PG_MSAC_Net\data\PU_bearing_dataset'
CWRU_DATA_PATH = r'C:\Users\33075\Desktop\Paper_1\PG_MSAC_Net\data\CWRU-bearing-dataset'
OTTAWA_DATA_PATH = r'C:\Users\33075\Desktop\Paper_1\PG_MSAC_Net\data\Ottawa Dataset'
PUT_DATA_PATH = r'C:\Users\33075\Desktop\Paper_1\PG_MSAC_Net\data\PUT\VariableSpeedAndLoad'

# --- 3. 默认训练超参数 ---
# 这些是默认值，每个数据集会根据需要覆盖
DEFAULT_BATCH_SIZE = 64
DEFAULT_MAX_EPOCHS = 150
DEFAULT_BASE_LR = 0.0004
DEFAULT_SOURCE_SHOT = 960  # 8:2比例，训练集80%
DEFAULT_TARGET_SHOT = 1200
NUM_TRIALS = 1

# --- 4. 数据集特定配置 (集中管理) ---
# =====================================
# 每个数据集都有其特定的优化参数，基于大量实验验证
# =====================================

# CWRU配置 - 标准基准数据集，收敛较快
CWRU_CONFIG = {
    'batch_size': 64,
    'max_epochs': 150,
    'base_lr': 0.0004,
    'source_shot': 960,
    'target_shot': 1200,
    'patience': 50,  # CWRU收敛快，不需要太大patience
    'domain_weight': 0.7,
    'physics_weight': 0.15,
    'validation_interval': 2,
}

# JNU配置 - 变速挑战，需要更多训练
JNU_CONFIG = {
    'batch_size': 32,  # 小batch提高稳定性
    'max_epochs': 50,
    'base_lr': 0.0002,
    'source_shot': 480,  # JNU数据复杂，使用较少样本避免过拟合
    'target_shot': 600,  # JNU特定的目标域样本数
    'patience': 30,  # 变速数据复杂，需要更多patience
    'domain_weight': 0.8,  # 加强域适应
    'physics_weight': 0.2,  # 加强物理约束
    'validation_interval': 3,
    'grad_clip_value': 1.0,  # JNU需要梯度裁剪
}

# SEU配置 - 齿轮箱数据，非常复杂
SEU_CONFIG = {
    'batch_size': 48,
    'max_epochs': 60,
    'base_lr': 0.0001,
    'source_shot': 300,
    'target_shot': 600,
    'patience': 40,  # 齿轮箱数据复杂
    'domain_weight': 0.75,
    'physics_weight': 0.25,  # 齿轮箱需要强物理约束
    'validation_interval': 5,
}

# PU配置 - 真实损伤数据，最具挑战性
PU_CONFIG = {
    'batch_size': 32,
    'max_epochs': 70,
    'base_lr': 0.0001,
    'source_shot': 200,
    'target_shot': 400,
    'patience': 50,  # PU最具挑战，需要大patience
    'domain_weight': 0.8,
    'physics_weight': 0.3,  # 强物理约束
    'validation_interval': 5,
}

# Ottawa配置 - 最复杂工况
OTTAWA_CONFIG = {
    'batch_size': 16,  # 极小batch防止过拟合
    'max_epochs': 80,
    'base_lr': 0.00005,  # 极小学习率
    'source_shot': 150,
    'target_shot': 300,
    'patience': 60,  # 最大patience
    'domain_weight': 0.85,  # 最强域适应
    'physics_weight': 0.35,  # 最强物理约束
    'validation_interval': 5,
    'grad_clip_value': 0.5,  # 严格梯度裁剪
}

# PUT配置 - 跨负载实验
PUT_CONFIG = {
    'batch_size': 32,
    'max_epochs': 80,
    'base_lr': 0.0001,
    'source_shot': 300,
    'target_shot': 600,
    'patience': 25,  # 中等patience
    'domain_weight': 0.7,
    'physics_weight': 0.2,
    'validation_interval': 4,
}

# --- 4. 三阶段训练配置 ---
STAGE_CONFIG = {
    'stage1_ratio': 0.25,
    'stage2_ratio': 0.6,
    'stage3_ratio': 0.15,
    'early_stopping_stage': 2,
    'validation_interval': 2
}

# ====================================================================================

# 修复：正确导入所有必需的模块
from models import FixedPGMSACNet, create_fixed_pg_msac_net
from datasets import (create_jnu_dataloaders, create_seu_dataloaders,
                      create_ottawa_dataloaders, create_pu_dataloaders,
                      create_cwru_dataloaders, create_put_dataloaders)
from training.trainer import FixedThreeStageProgressiveTrainer
from training.seu_optimizer import SEUSpecificOptimizer, SEUDataAugmentation
# from training.loss_functions import SEUEnhancedLoss  # 已弃用，使用simplified_loss_functions
from utils.universal_visualization import UniversalVisualizer


@dataclass
class OptimizedDataConfig:
    dataset_name: str = 'unknown'
    data_root: str = ''
    sample_len: int = 1024
    num_classes: int = 4
    normalize_type: str = 'mean~std'
    source_shot: int = DEFAULT_SOURCE_SHOT
    target_shot: int = DEFAULT_TARGET_SHOT
    class_names: List[str] = field(default_factory=list)
    cross_domain_info: str = ''
    # JNU特定
    source_speed: int = 0
    target_speed: int = 0
    # SEU特定
    source_frequency: str = ''
    target_frequency: str = ''
    source_load: str = ''
    target_load: str = ''
    # PU特定
    source_condition: str = ''
    target_condition: str = ''
    # CWRU特定
    source_loads: List[str] = field(default_factory=list)
    target_loads: List[str] = field(default_factory=list)
    # Ottawa特定
    source_conditions: List[str] = field(default_factory=list)
    target_conditions: List[str] = field(default_factory=list)
    # PUT特定
    source_subset: str = ''
    target_subset: str = ''


@dataclass
class OptimizedTrainingConfig:
    batch_size: int = DEFAULT_BATCH_SIZE
    max_epochs: int = DEFAULT_MAX_EPOCHS
    base_lr: float = DEFAULT_BASE_LR
    weight_decay: float = 1e-2
    num_workers: int = 0
    stage_config: Dict = field(default_factory=lambda: STAGE_CONFIG)
    validation_interval: int = 2
    lambda_classification: float = 1.0
    lambda_physics: float = 0.15  # 默认物理特征权重
    lambda_domain: float = 0.7  # 默认域适应权重
    lambda_protection: float = 0.1
    early_stopping: bool = True
    patience: int = 20  # 默认早停值，各数据集会覆盖
    grad_clip: bool = True
    grad_clip_value: float = 1.0  # 默认梯度裁剪值
    domain_adaptation: bool = True
    lr_scheduler: str = 'MultiStepLR'
    milestone_stages: bool = True


# 简单的配置容器类，替代原来的UniversalConfig
class UniversalConfig:
    """统一配置容器"""
    def __init__(self, data_path: str = '', dataset_type: str = 'unknown', **kwargs):
        self.data_path = data_path
        self.dataset_type = dataset_type
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.seed = 42
        self.save_dir = './checkpoints'
        self.results_dir = './results'
        
        # 添加模型配置
        from dataclasses import dataclass
        
        @dataclass
        class MPIEConfig:
            input_dim: int = 20
            output_dim: int = 23
            use_physics_constraint: bool = True
            rotation_freq_range: tuple = (10, 50)
            kurtosis_threshold: float = 3.0
        
        @dataclass
        class AMSCNNConfig:
            conv_channels: list = None
            kernel_sizes: list = None
            scale_channels: int = 32  # 添加缺失的scale_channels
            dropout_rate: float = 0.3
            multi_scale_factors: list = None
            
            def __post_init__(self):
                if self.conv_channels is None:
                    self.conv_channels = [128, 256]  # 修正为实际使用的通道数
                if self.kernel_sizes is None:
                    self.kernel_sizes = [3, 7, 15]
                if self.multi_scale_factors is None:
                    self.multi_scale_factors = [1, 2, 4]
        
        @dataclass
        class MSGDAConfig:
            domain_weight: float = 0.7
            consistency_weight: float = 0.15
            separation_weight: float = 0.2
            num_kernels: int = 5
        
        # 初始化模型配置
        self.mpie = MPIEConfig()
        self.amscnn = AMSCNNConfig()
        self.msgda = MSGDAConfig()
        
        # 将传入的其他参数作为属性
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
            print(f"MSGDA Consistency Weight: {self.msgda.consistency_weight}")
            print(f"Separation Loss Weight: {self.msgda.separation_weight}")
        print("=" * 60)

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_optimized_experiment_config(task_name: str):
    data_config = OptimizedDataConfig()
    training_config = OptimizedTrainingConfig()

    if task_name in JNU_CROSS_SPEED_TASKS:
        source_speed, target_speed, cross_info = JNU_CROSS_SPEED_TASKS[task_name]
        data_config.dataset_name = 'JNU_Cross_Speed'
        data_config.data_root = JNU_DATA_PATH
        data_config.num_classes = 4
        data_config.class_names = ['Normal', 'ib', 'tb', 'ob']
        data_config.source_speed = source_speed
        data_config.target_speed = target_speed
        data_config.cross_domain_info = cross_info
        
        # 应用JNU特定配置
        for key, value in JNU_CONFIG.items():
            if hasattr(training_config, key):
                setattr(training_config, key, value)
            if key == 'domain_weight':
                training_config.lambda_domain = value
            elif key == 'physics_weight':
                training_config.lambda_physics = value
        data_config.source_shot = JNU_CONFIG['source_shot']
        data_config.target_shot = JNU_CONFIG['target_shot']
        print(f"[CONFIG] 应用JNU配置: patience={JNU_CONFIG['patience']}, epochs={JNU_CONFIG['max_epochs']}")

    elif task_name in SEU_CROSS_CONDITION_TASKS:
        source_freq, target_freq, source_load, target_load, cross_info = SEU_CROSS_CONDITION_TASKS[task_name]
        data_config.dataset_name = 'SEU_Cross_Condition'
        data_config.data_root = SEU_DATA_PATH
        data_config.num_classes = 5
        data_config.class_names = ['health', 'ball', 'inner', 'outer', 'comb']
        data_config.source_frequency = source_freq
        data_config.target_frequency = target_freq
        data_config.source_load = source_load
        data_config.target_load = target_load
        data_config.cross_domain_info = cross_info

    elif task_name in PU_TASK_CONFIGS:
        source_cond, target_cond, cross_info = PU_TASK_CONFIGS[task_name]
        data_config.dataset_name = 'PU_Cross_Condition'
        data_config.data_root = PU_DATA_PATH
        data_config.num_classes = 4
        data_config.class_names = ['Healthy', 'Outer_Race_Fault', 'Inner_Race_Fault', 'Compound_Fault']
        data_config.source_condition = source_cond
        data_config.target_condition = target_cond
        data_config.cross_domain_info = cross_info

    elif task_name in CWRU_CROSS_LOAD_TASKS:
        source_loads, target_loads, cross_info = CWRU_CROSS_LOAD_TASKS[task_name]
        data_config.dataset_name = 'CWRU_Cross_Load'
        data_config.data_root = CWRU_DATA_PATH
        data_config.num_classes = 4
        data_config.class_names = ['Normal', 'Inner_Race', 'Ball', 'Outer_Race']
        data_config.source_loads = source_loads
        data_config.target_loads = target_loads
        data_config.cross_domain_info = cross_info
        
        # 应用CWRU特定配置
        for key, value in CWRU_CONFIG.items():
            if hasattr(training_config, key):
                setattr(training_config, key, value)
            if key == 'domain_weight':
                training_config.lambda_domain = value
            elif key == 'physics_weight':
                training_config.lambda_physics = value
        data_config.source_shot = CWRU_CONFIG['source_shot']
        data_config.target_shot = CWRU_CONFIG['target_shot']
        print(f"[CONFIG] 应用CWRU配置: patience={CWRU_CONFIG['patience']}, epochs={CWRU_CONFIG['max_epochs']}")

    elif task_name in OTTAWA_CROSS_CONDITION_TASKS:
        source_conds, target_conds, cross_info = OTTAWA_CROSS_CONDITION_TASKS[task_name]
        data_config.dataset_name = 'Ottawa_Cross_Condition'
        data_config.data_root = OTTAWA_DATA_PATH
        data_config.num_classes = 3
        data_config.class_names = ['Healthy', 'Inner_Race_Fault', 'Outer_Race_Fault']
        data_config.source_conditions = source_conds
        data_config.target_conditions = target_conds
        data_config.cross_domain_info = cross_info
        
        # 应用Ottawa特定配置
        for key, value in OTTAWA_CONFIG.items():
            if hasattr(training_config, key):
                setattr(training_config, key, value)
            if key == 'domain_weight':
                training_config.lambda_domain = value
            elif key == 'physics_weight':
                training_config.lambda_physics = value
        data_config.source_shot = OTTAWA_CONFIG['source_shot']
        data_config.target_shot = OTTAWA_CONFIG['target_shot']
        print(f"[CONFIG] 应用Ottawa配置: patience={OTTAWA_CONFIG['patience']}, epochs={OTTAWA_CONFIG['max_epochs']}")

    elif task_name in PUT_CROSS_LOAD_TASKS:
        source_subset, target_subset, cross_info = PUT_CROSS_LOAD_TASKS[task_name]
        data_config.dataset_name = 'PUT_Cross_Load'
        data_config.data_root = PUT_DATA_PATH
        data_config.num_classes = 3
        data_config.class_names = ['NS', 'IF', 'RF']
        data_config.source_subset = source_subset
        data_config.target_subset = target_subset
        data_config.cross_domain_info = cross_info
        
        # 应用PUT特定配置
        for key, value in PUT_CONFIG.items():
            if hasattr(training_config, key):
                setattr(training_config, key, value)
            if key == 'domain_weight':
                training_config.lambda_domain = value
            elif key == 'physics_weight':
                training_config.lambda_physics = value
        data_config.source_shot = PUT_CONFIG['source_shot']
        data_config.target_shot = PUT_CONFIG['target_shot']
        print(f"[CONFIG] 应用PUT配置: patience={PUT_CONFIG['patience']}, epochs={PUT_CONFIG['max_epochs']}")

    elif task_name == 'OTTAWA_INTRA_DOMAIN':  # 保留原始的Ottawa任务
        data_config.dataset_name = 'Ottawa_Intra_Domain'
        data_config.data_root = OTTAWA_DATA_PATH
        data_config.num_classes = 3
        data_config.class_names = ['Healthy', 'Inner_Race_Fault', 'Outer_Race_Fault']
        data_config.cross_domain_info = "Ottawa Time-varying Speed (Intra-domain)"

    else:
        raise ValueError(f"Unknown EXPERIMENT_TASK: {task_name}")

    config = UniversalConfig(data_path=data_config.data_root, dataset_type=data_config.dataset_name)
    config.data = data_config
    config.training = training_config

    return config


def load_datasets_for_task(config, task_name: str):
    print(f"Loading datasets for task: {task_name}")

    common_params = {
        'sample_len': config.data.sample_len,
        'batch_size': config.training.batch_size,
        'num_workers': config.training.num_workers,
        'normalize_type': config.data.normalize_type
    }

    if task_name in JNU_CROSS_SPEED_TASKS:
        return create_jnu_dataloaders(
            data_path=config.data.data_root, source_speed=config.data.source_speed,
            target_speed=config.data.target_speed, source_shot=config.data.source_shot,
            target_shot=config.data.target_shot, fault_types=config.data.class_names,
            **common_params
        )
    elif task_name in SEU_CROSS_CONDITION_TASKS:
        return create_seu_dataloaders(
            data_path=config.data.data_root, source_frequency=config.data.source_frequency,
            target_frequency=config.data.target_frequency, source_load=config.data.source_load,
            target_load=config.data.target_load, source_shot=config.data.source_shot,
            target_shot=config.data.target_shot, fault_types=config.data.class_names,
            **common_params
        )
    elif task_name in PU_TASK_CONFIGS:
        return create_pu_dataloaders(
            data_path=config.data.data_root, source_condition=config.data.source_condition,
            target_condition=config.data.target_condition, source_shot=config.data.source_shot,
            target_shot=config.data.target_shot, enable_augmentation=True,
            augment_prob=0.3, **common_params
        )
    elif task_name in CWRU_CROSS_LOAD_TASKS:
        return create_cwru_dataloaders(
            data_path=config.data.data_root, source_loads=config.data.source_loads,
            target_loads=config.data.target_loads, source_shot=config.data.source_shot,
            target_shot=config.data.target_shot, **common_params
        )
    elif task_name in OTTAWA_CROSS_CONDITION_TASKS:
        return create_ottawa_dataloaders(
            data_path=config.data.data_root, source_conditions=config.data.source_conditions,
            target_conditions=config.data.target_conditions, source_shot=config.data.source_shot,
            target_shot=config.data.target_shot, **common_params
        )
    elif task_name in PUT_CROSS_LOAD_TASKS:
        return create_put_dataloaders(
            data_path=config.data.data_root, source_subset=config.data.source_subset,
            target_subset=config.data.target_subset, source_shot=config.data.source_shot,
            target_shot=config.data.target_shot, **common_params
        )
    elif task_name == 'OTTAWA_INTRA_DOMAIN':  # 保留原始逻辑
        print(f"使用Ottawa数据加载器 (Intra-domain)")
        # 注意：此模式下，源和目标是相同的数据
        loader = create_ottawa_dataloaders(
            data_path=config.data.data_root,
            source_conditions=['A', 'B', 'C', 'D'],  # 加载所有工况
            target_conditions=['A', 'B', 'C', 'D'],
            source_shot=config.data.source_shot,
            target_shot=config.data.target_shot,
            **common_params
        )['source_train']  # 只取一个加载器
        return {'source_train': loader, 'source_test': loader, 'target': loader}
    else:
        raise ValueError(f"Unknown task: {task_name}")


def collect_visualization_data(model, dataloaders, config):
    model.eval()
    device = next(model.parameters()).device
    visualization_data = {}

    print("开始收集可视化数据 (将处理全部测试样本)...")

    source_vis_loader = dataloaders['source_test']
    target_vis_loader = dataloaders['target']

    with torch.no_grad():
        all_features, all_labels, all_domains = [], [], []

        for data, labels in source_vis_loader:
            data = data.to(device)
            features = model.extract_features(data)['deep_features']
            all_features.append(features.cpu())
            all_labels.append(labels)
            all_domains.append(torch.zeros(len(labels)))

        for data, labels in target_vis_loader:
            data = data.to(device)
            features = model.extract_features(data)['deep_features']
            all_features.append(features.cpu())
            all_labels.append(labels)
            all_domains.append(torch.ones(len(labels)))

        if all_features:
            visualization_data['tsne_data'] = {
                'features': torch.cat(all_features, dim=0),
                'labels': torch.cat(all_labels, dim=0),
                'domains': torch.cat(all_domains, dim=0)
            }

        confusion_data = {}
        for domain_name, loader in [('Source', dataloaders['source_test']), ('Target', dataloaders['target'])]:
            predictions, true_labels, probabilities = [], [], []
            for data, labels in loader:
                data = data.to(device)
                outputs = model(data)
                if isinstance(outputs, tuple): outputs = outputs[0]
                probs = torch.softmax(outputs, dim=1)
                _, predicted = torch.max(outputs, 1)
                predictions.extend(predicted.cpu().numpy())
                true_labels.extend(labels.numpy())
                probabilities.extend(probs.cpu().detach().numpy())
            confusion_data[domain_name] = {
                'y_true': np.array(true_labels), 
                'y_pred': np.array(predictions),
                'y_prob': np.array(probabilities)
            }
        visualization_data['confusion_data'] = confusion_data

        try:
            sample_data, _ = next(iter(source_vis_loader))
            visualization_data['physical_importance'] = model.physical_encoder.get_feature_importance(
                sample_data[:1].to(device))
        except Exception:
            visualization_data['physical_importance'] = None

    return visualization_data


def run_optimized_experiment(config, dataset_type, num_trials=NUM_TRIALS):
    set_seed(42)
    dataloaders = load_datasets_for_task(config, dataset_type)
    if not all(k in dataloaders for k in ['source_train', 'target', 'source_test']):
        print(f"Dataloaders creation failed for task {dataset_type}.")
        return None

    model = create_fixed_pg_msac_net(
        num_classes=config.data.num_classes,
        sample_len=config.data.sample_len,
        config=config
    )

    trainer = FixedThreeStageProgressiveTrainer(
        model=model,
        config=config,
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    )
    
    # 保存trainer引用以供增强评估使用
    config.last_trainer = trainer
    
    # SEU数据集专用优化
    if 'seu' in dataset_type.lower():
        print("🔧 Applying SEU-specific optimizations...")
        seu_optimizer = SEUSpecificOptimizer(trainer)
        
        # SEU数据集直接使用OptimalLossCombination，无需额外增强
        
        # 设置SEU专用训练配置
        seu_config = seu_optimizer.get_seu_training_config()
        print(f"✅ SEU training configuration: {seu_config['training_strategy']}")
        
        # 存储优化器以便训练过程中使用
        trainer.seu_optimizer = seu_optimizer

    print("\nStarting Domain Adaptation Training...")
    start_time = time.time()
    # 为SEU数据集传递数据集名称以便损失函数使用
    trainer.dataset_name = dataset_type
    
    trainer.fit(
        train_loader=dataloaders['source_train'],
        val_loader=dataloaders['source_test'],
        target_loader=dataloaders['target']
    )
    training_time = time.time() - start_time

    print("\n Evaluating Model...")
    test_results = trainer.cross_domain_evaluate(
        source_loader=dataloaders['source_test'],
        target_loader=dataloaders['target']
    )
    training_summary = trainer.get_training_summary()

    results = {
        'target_accuracy': test_results['target']['accuracy'],
        'source_accuracy': test_results['source']['accuracy'],
        'domain_gap': test_results['domain_gap'],
        'transfer_ratio': test_results['transfer_ratio'],
        'training_time': training_time,
        'train_history': trainer.train_history,
        'val_history': trainer.val_history,
        'target_history': trainer.target_history,
        'test_results': test_results,
        'training_summary': training_summary,
        'best_target_accuracy': training_summary['best_target_accuracy']
    }

    try:
        results.update(collect_visualization_data(model, dataloaders, config))
    except Exception as e:
        print(f"Visualization data collection failed: {e}")

    print(f"Training completed in {training_time:.1f}s. Best Target Accuracy: {results['best_target_accuracy']:.4f}")
    return results


def main():
    print(f"Optimized PG-MSAC-Net: {EXPERIMENT_TASK}")
    print("=" * 80)

    task_prefix_mapping = {
        'JNU': JNU_DATA_PATH,
        'SEU': SEU_DATA_PATH,
        'PU': PU_DATA_PATH,
        'CWRU': CWRU_DATA_PATH,
        'OTTAWA': OTTAWA_DATA_PATH,
        'PUT': PUT_DATA_PATH,
    }

    required_path = None
    for prefix, path in task_prefix_mapping.items():
        if EXPERIMENT_TASK.startswith(prefix):
            required_path = path
            break

    if not required_path or not os.path.exists(required_path):
        print(f"数据集路径不存在或未配置: {required_path}")
        print(f"   请检查 main.py 中的路径配置和任务名称。")
        return 1

    all_valid_tasks = (list(JNU_CROSS_SPEED_TASKS.keys()) +
                       list(SEU_CROSS_CONDITION_TASKS.keys()) +
                       list(PU_TASK_CONFIGS.keys()) +
                       list(CWRU_CROSS_LOAD_TASKS.keys()) +
                       list(OTTAWA_CROSS_CONDITION_TASKS.keys()) +
                       list(PUT_CROSS_LOAD_TASKS.keys()) +
                       ['OTTAWA_INTRA_DOMAIN'])

    if EXPERIMENT_TASK not in all_valid_tasks:
        print(f"未知的实验任务: {EXPERIMENT_TASK}")
        return 1

    config = create_optimized_experiment_config(EXPERIMENT_TASK)
    config.print_config()

    all_results = []
    final_run_data = {}

    for i in range(NUM_TRIALS):
        print(f"\n{'=' * 20} TRIAL {i + 1}/{NUM_TRIALS} {'=' * 20}")
        try:
            trial_result = run_optimized_experiment(config, EXPERIMENT_TASK)
            if trial_result:
                all_results.append(trial_result)
                final_run_data = trial_result
        except Exception as e:
            print(f"Trial {i + 1} failed: {e}")
            import traceback
            traceback.print_exc()

    if all_results:
        mean_best_target_acc = np.mean([r['best_target_accuracy'] for r in all_results])
        std_best_target_acc = np.std([r['best_target_accuracy'] for r in all_results])

        print("\n" + "=" * 80)
        print(f"FINAL RESULTS ({NUM_TRIALS} Trials) for {EXPERIMENT_TASK}")
        print(f"  Cross-Domain: {config.data.cross_domain_info}")
        print("=" * 80)
        print(f"  Best Target Accuracy:  {mean_best_target_acc:.4f} ± {std_best_target_acc:.4f}")
        print("=" * 80)

        print("\nGenerating visualizations...")
        visualizer = None  # 初始化为None，供后续使用
        try:
            visualizer = UniversalVisualizer(config)
            stats = {
                'mean_target_accuracy': np.mean([r['target_accuracy'] for r in all_results]),
                'std_target_accuracy': np.std([r['target_accuracy'] for r in all_results]),
                'mean_source_accuracy': np.mean([r['source_accuracy'] for r in all_results]),
                'std_source_accuracy': np.std([r['source_accuracy'] for r in all_results]),
                'num_trials': len(all_results),
                'mean_best_target_accuracy': mean_best_target_acc,
                'std_best_target_accuracy': std_best_target_acc
            }
            final_run_data['stats'] = stats
            visualizer.generate_all_visualizations(final_run_data)
        except Exception as e:
            print(f"Visualization failed: {e}")
        
        # 新增：运行增强评估
        print("\n" + "="*80)
        print("🎯 开始增强评估分析...")
        print("="*80)
        try:
            from evaluation.enhanced_evaluator import EnhancedEvaluator
            
            # 重新加载最佳模型进行评估
            model = create_fixed_pg_msac_net(
                num_classes=config.data.num_classes,
                sample_len=config.data.sample_len,
                config=config
            )
            model = model.to(config.device)
            
            # 关键修复：加载训练好的模型权重
            best_model_path = os.path.join(config.save_dir if hasattr(config, 'save_dir') else './checkpoints', 'best_model.pth')
            if os.path.exists(best_model_path):
                print(f"✅ 加载最佳模型权重: {best_model_path}")
                checkpoint = torch.load(best_model_path, map_location=config.device)
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                print(f"⚠️ 警告：未找到最佳模型文件 {best_model_path}，使用当前训练的模型")
                # 如果没有找到保存的模型，使用训练器中的模型
                if hasattr(config, 'last_trainer') and hasattr(config.last_trainer, 'model'):
                    print("📌 使用训练器中的模型状态")
                    model = config.last_trainer.model
            
            model.eval()
            
            # 创建评估器
            evaluator = EnhancedEvaluator(
                num_classes=config.data.num_classes,
                class_names=config.data.class_names
            )
            
            # 重新加载数据用于评估
            dataloaders = load_datasets_for_task(config, EXPERIMENT_TASK)
            
            # 评估并生成报告
            all_preds = []
            all_labels = []
            all_probs = []  # 添加概率收集
            
            print("📊 计算增强指标...")
            with torch.no_grad():
                for data, labels in dataloaders['target']:
                    data = data.to(config.device)
                    outputs = model(data)
                    if isinstance(outputs, tuple):
                        logits = outputs[0]
                    else:
                        logits = outputs
                    # 计算概率
                    probs = torch.softmax(logits, dim=1)
                    _, predicted = torch.max(logits, 1)
                    all_preds.extend(predicted.cpu().numpy())
                    all_labels.extend(labels.numpy())
                    all_probs.extend(probs.cpu().numpy())
            
            # 计算增强指标（包括AUC-ROC）
            enhanced_metrics = evaluator.compute_classification_metrics(
                np.array(all_labels), 
                np.array(all_preds),
                np.array(all_probs)  # 传入概率用于计算AUC-ROC
            )
            
            print(f"\n📈 目标域增强评估结果:")
            print(f"   - F1-Score:  {enhanced_metrics['f1_score']:.4f}")
            print(f"   - Precision: {enhanced_metrics['precision']:.4f}")
            print(f"   - Recall:    {enhanced_metrics['recall']:.4f}")
            print(f"   - AUC-ROC:   {enhanced_metrics['auc_roc']:.4f}")
            
            print(f"\n📊 各类别F1-Score:")
            for cls, f1 in enhanced_metrics['per_class']['f1_score'].items():
                print(f"   - {cls}: {f1:.4f}")
            
            # 保存增强评估结果到主实验文件夹
            # 使用与主可视化相同的文件夹
            if visualizer and hasattr(visualizer, 'experiment_folder'):
                enhanced_save_dir = visualizer.experiment_folder
                print(f"📁 使用主实验文件夹保存增强评估结果")
            else:
                # 如果没有visualizer，创建一个临时的文件夹
                from datetime import datetime
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                dataset_name = config.data.dataset_name.replace(' ', '_')
                cross_info = config.data.cross_domain_info.replace(' ', '').replace('->', '_to_')
                folder_name = f"{dataset_name}_{cross_info}_shot{config.data.target_shot}_{timestamp}"
                enhanced_save_dir = os.path.join(config.results_dir, 'visualizations', folder_name)
                os.makedirs(enhanced_save_dir, exist_ok=True)
            
            # 生成原始的增强评估可视化
            evaluator.visualize_metrics_comparison(
                enhanced_metrics,
                os.path.join(enhanced_save_dir, 'enhanced_metrics.png')
            )
            
            # 新增：生成学术论文级别的增强可视化
            print("\n📊 生成学术论文级别的增强可视化...")
            from utils.enhanced_visualization import EnhancedVisualizer, split_enhanced_metrics_visualization
            
            # 创建增强可视化器
            enhanced_viz = EnhancedVisualizer(enhanced_save_dir, config.data.class_names)
            
            # 1. 拆分拥挤的增强评估图表
            print("   - 拆分增强评估图表...")
            split_enhanced_metrics_visualization(enhanced_metrics, enhanced_save_dir)
            
            # 2. 生成ROC曲线（需要概率输出）
            if 'y_prob' in final_run_data.get('confusion_data', {}).get('Target', {}):
                print("   - 生成ROC曲线...")
                y_prob = final_run_data['confusion_data']['Target']['y_prob']
                enhanced_viz.plot_roc_curves(
                    np.array(all_labels), 
                    y_prob,
                    title="Target Domain ROC Curves"
                )
            
            # 3. 生成性能雷达图
            print("   - 生成性能雷达图...")
            enhanced_viz.plot_performance_radar(enhanced_metrics)
            
            # 4. 生成跨域迁移矩阵（如果有多个数据集的结果）
            if hasattr(config, 'transfer_results'):
                print("   - 生成跨域迁移矩阵...")
                enhanced_viz.plot_cross_domain_transfer_matrix(
                    config.transfer_results,
                    datasets=['CWRU', 'JNU', 'Ottawa']
                )
            
            # 5. 生成详细的特征重要性分析（23个物理特征）
            if 'feature_importance' in final_run_data:
                print("   - 生成详细特征重要性分析...")
                feature_names = [
                    'Mean', 'Std', 'RMS', 'Peak', 'Peak2Peak', 'ShapeFactor', 'CrestFactor',
                    'ImpulseFactor', 'MarginFactor', 'Energy', 'Kurtosis', 'Skewness',
                    'FFT_DC', 'FFT_Fund', 'FFT_2nd', 'FFT_3rd', 'FFT_4th', 'FFT_5th',
                    'WPT_E1', 'WPT_E2', 'WPT_E3', 'WPT_E4', 'WPT_E5'
                ]
                enhanced_viz.plot_feature_importance_detailed(
                    feature_names,
                    final_run_data['feature_importance']
                )
            
            # 6. 生成训练对比图（如果有传统训练结果）
            if hasattr(config, 'traditional_history'):
                print("   - 生成三阶段vs传统训练对比...")
                enhanced_viz.plot_training_comparison(
                    config.traditional_history,
                    final_run_data.get('train_history', {})
                )
            
            # 7. 生成统计显著性分析（如果有多次运行结果）
            if len(all_results) > 1:
                print("   - 生成统计显著性分析...")
                target_accuracies = [r['target_accuracy'] for r in all_results]
                source_accuracies = [r['source_accuracy'] for r in all_results]
                enhanced_viz.plot_statistical_significance(
                    source_accuracies, target_accuracies,
                    labels=('Source Domain', 'Target Domain')
                )
            
            # 8. 生成特征分布分析（如果有特征数据）
            if 'tsne_data' in final_run_data:
                print("   - 生成特征分布分析...")
                features = final_run_data['tsne_data']['features']
                labels = final_run_data['tsne_data']['labels']
                if features.shape[1] >= 6:  # 确保有足够的特征
                    enhanced_viz.plot_feature_distribution(features, labels)
            
            print(f"\n✅ 所有增强可视化完成！结果已保存至: {enhanced_save_dir}")
            
        except Exception as e:
            print(f"⚠️ 增强评估失败: {e}")
            import traceback
            traceback.print_exc()
        
        # 新增：模型性能分析
        print("\n" + "="*80)
        print("📊 模型性能分析...")
        print("="*80)
        try:
            from utils.model_profiler import profile_pg_msac_net
            
            # 分析模型
            model_info = profile_pg_msac_net(model, sample_len=config.data.sample_len)
            
            # 新增：实验日志记录
            from utils.experiment_logger import create_experiment_logger
            
            # 创建实验记录器
            logger = create_experiment_logger()
            
            # 准备实验配置 - 从任务名称解析源域和目标域
            source_domain, target_domain = 'unknown', 'unknown'
            if 'CWRU' in EXPERIMENT_TASK:
                if '0hp' in EXPERIMENT_TASK.lower():
                    source_domain = '0HP'
                if '3hp' in EXPERIMENT_TASK.lower():
                    target_domain = '3HP'
            elif 'JNU' in EXPERIMENT_TASK:
                parts = EXPERIMENT_TASK.split('_')
                if '800' in EXPERIMENT_TASK:
                    source_domain = '800RPM'
                if '600' in EXPERIMENT_TASK:
                    target_domain = '600RPM'
            elif 'SEU' in EXPERIMENT_TASK:
                if '20Hz' in EXPERIMENT_TASK:
                    source_domain = '20Hz'
                if '30Hz' in EXPERIMENT_TASK:
                    target_domain = '30Hz'
            elif 'PUT' in EXPERIMENT_TASK:
                if 'PUT1' in EXPERIMENT_TASK:
                    source_domain = 'N15Hz1V1'
                if 'PUT6' in EXPERIMENT_TASK:
                    target_domain = 'N15Hz1V2'
            
            exp_config = {
                'experiment_task': EXPERIMENT_TASK,
                'data': {
                    'dataset_name': config.data.dataset_name,
                    'source_domain': source_domain,
                    'target_domain': target_domain,
                    'num_classes': config.data.num_classes,
                },
                'training': {
                    'batch_size': config.training.batch_size,
                    'base_lr': config.training.base_lr,
                    'max_epochs': config.training.max_epochs,
                    'patience': config.training.patience,
                    'optimizer': 'AdamW',
                },
                'model': {
                    'name': 'PG-MSAC-Net',
                    'mpie_output_dim': config.mpie.output_dim if hasattr(config, 'mpie') else 23,
                    'dropout': config.amscnn.dropout if hasattr(config, 'amscnn') else 0.3,
                }
            }
            
            # 准备实验结果 - 使用正确的变量引用
            exp_results = {
                'total_epochs': final_run_data.get('training_summary', {}).get('total_epochs', 0),
                'best_epoch': final_run_data.get('training_summary', {}).get('best_epoch', 0),
                'training_time': final_run_data.get('training_time', 0),
                'source_accuracy': final_run_data.get('test_results', {}).get('source', {}).get('accuracy', 0),
                'target_accuracy': final_run_data.get('target_accuracy', 0),
                'f1_score': enhanced_metrics.get('f1_score', 0),
                'precision': enhanced_metrics.get('precision', 0),
                'recall': enhanced_metrics.get('recall', 0),
                'auc_roc': enhanced_metrics.get('auc_roc', 0),
                'confusion_matrix': enhanced_metrics.get('confusion_matrix', []),
                'per_class': enhanced_metrics.get('per_class', {}),
                'train_history': final_run_data.get('train_history', {}),
                'val_history': final_run_data.get('val_history', {}),
                'target_history': final_run_data.get('target_history', {}),
            }
            
            # 记录实验
            json_path = logger.log_experiment(exp_config, exp_results, model_info)
            
            # 生成实验报告
            print("\n📈 生成实验报告...")
            report = logger.generate_report()
            print("\n" + report)
            
        except Exception as e:
            print(f"⚠️ 模型分析或日志记录失败: {e}")
            
    else:
        print("All trials failed. Please check your configuration and data paths.")

    return 0


if __name__ == '__main__':
    sys.exit(main())