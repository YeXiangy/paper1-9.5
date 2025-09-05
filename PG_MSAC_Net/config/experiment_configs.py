"""
实验配置管理模块
集中管理所有数据集的配置参数
"""

# ==================== 默认训练参数 ====================
DEFAULT_BATCH_SIZE = 64
DEFAULT_MAX_EPOCHS = 30
DEFAULT_BASE_LR = 0.0004
DEFAULT_SOURCE_SHOT = 960  # 8:2比例
DEFAULT_TARGET_SHOT = 1200
NUM_TRIALS = 1

# ==================== 数据集配置 ====================

# CWRU配置 - 标准基准数据集
CWRU_CONFIG = {
    'batch_size': 64,
    'max_epochs': 30,
    'base_lr': 0.0004,
    'source_shot': 960,
    'target_shot': 1200,
    'patience': 15,  # CWRU收敛快
    'domain_weight': 0.7,
    'physics_weight': 0.15,
    'validation_interval': 2,
}

# JNU配置 - 变速挑战
JNU_CONFIG = {
    'batch_size': 32,
    'max_epochs': 50,
    'base_lr': 0.0002,
    'source_shot': 480,
    'target_shot': 600,
    'patience': 30,  # 变速数据复杂
    'domain_weight': 0.8,
    'physics_weight': 0.2,
    'validation_interval': 3,
    'grad_clip_value': 1.0,
}

# SEU配置 - 齿轮箱数据
SEU_CONFIG = {
    'batch_size': 48,
    'max_epochs': 60,
    'base_lr': 0.0001,
    'source_shot': 300,
    'target_shot': 600,
    'patience': 40,
    'domain_weight': 0.75,
    'physics_weight': 0.25,
    'validation_interval': 5,
}

# PU配置 - 真实损伤数据
PU_CONFIG = {
    'batch_size': 32,
    'max_epochs': 70,
    'base_lr': 0.0001,
    'source_shot': 200,
    'target_shot': 400,
    'patience': 50,
    'domain_weight': 0.8,
    'physics_weight': 0.3,
    'validation_interval': 5,
}

# Ottawa配置 - 最复杂工况
OTTAWA_CONFIG = {
    'batch_size': 16,
    'max_epochs': 80,
    'base_lr': 0.00005,
    'source_shot': 150,
    'target_shot': 300,
    'patience': 60,
    'domain_weight': 0.85,
    'physics_weight': 0.35,
    'validation_interval': 5,
    'grad_clip_value': 0.5,
}

# PUT配置 - 跨负载实验
PUT_CONFIG = {
    'batch_size': 32,
    'max_epochs': 80,
    'base_lr': 0.0001,
    'source_shot': 300,
    'target_shot': 600,
    'patience': 25,
    'domain_weight': 0.7,
    'physics_weight': 0.2,
    'validation_interval': 4,
}

# ==================== 三阶段训练配置 ====================
STAGE_CONFIG = {
    'stage1_ratio': 0.25,
    'stage2_ratio': 0.6,
    'stage3_ratio': 0.15,
    'early_stopping_stage': 2,
    'validation_interval': 2
}

# ==================== 实验任务定义 ====================

# JNU跨转速实验
JNU_CROSS_SPEED_TASKS = {
    'JNU_800_TO_600': (800, 600, "JNU 800rpm -> 600rpm"),
    'JNU_800_TO_1000': (800, 1000, "JNU 800rpm -> 1000rpm"),
    'JNU_600_TO_800': (600, 800, "JNU 600rpm -> 800rpm"),
    'JNU_600_TO_1000': (600, 1000, "JNU 600rpm -> 1000rpm"),
    'JNU_1000_TO_800': (1000, 800, "JNU 1000rpm -> 800rpm"),
    'JNU_1000_TO_600': (1000, 600, "JNU 1000rpm -> 600rpm"),
}

# SEU跨工况实验
SEU_CROSS_CONDITION_TASKS = {
    'SEU_20HZ0V_TO_30HZ2V': ('20', '30', '0', '2', "SEU 20Hz-0V -> 30Hz-2V"),
    'SEU_30HZ2V_TO_20HZ0V': ('30', '20', '2', '0', "SEU 30Hz-2V -> 20Hz-0V"),
}

# PU实验任务
PU_TASK_CONFIGS = {
    'PU_N15_M07_F10_K001': ('N15_M07_F10', 'K001', "PU Normal -> K001"),
    'PU_N15_M07_F10_K002': ('N15_M07_F10', 'K002', "PU Normal -> K002"),
}

# CWRU跨负载实验
CWRU_CROSS_LOAD_TASKS = {
    'CWRU_0HP_TO_1HP': (['0'], ['1'], "CWRU 0hp -> 1hp"),
    'CWRU_0HP_TO_2HP': (['0'], ['2'], "CWRU 0hp -> 2hp"),
    'CWRU_0HP_TO_3HP': (['0'], ['3'], "CWRU 0hp -> 3hp"),
    'CWRU_1HP_TO_0HP': (['1'], ['0'], "CWRU 1hp -> 0hp"),
    'CWRU_1HP_TO_2HP': (['1'], ['2'], "CWRU 1hp -> 2hp"),
    'CWRU_1HP_TO_3HP': (['1'], ['3'], "CWRU 1hp -> 3hp"),
    'CWRU_2HP_TO_0HP': (['2'], ['0'], "CWRU 2hp -> 0hp"),
    'CWRU_2HP_TO_1HP': (['2'], ['1'], "CWRU 2hp -> 1hp"),
    'CWRU_2HP_TO_3HP': (['2'], ['3'], "CWRU 2hp -> 3hp"),
    'CWRU_3HP_TO_0HP': (['3'], ['0'], "CWRU 3hp -> 0hp"),
    'CWRU_3HP_TO_1HP': (['3'], ['1'], "CWRU 3hp -> 1hp"),
    'CWRU_3HP_TO_2HP': (['3'], ['2'], "CWRU 3hp -> 2hp"),
}

# Ottawa跨条件实验
OTTAWA_CROSS_CONDITION_TASKS = {
    'OTTAWA_A_TO_B': (['A'], ['B'], "Ottawa Condition A -> B"),
    'OTTAWA_A_TO_C': (['A'], ['C'], "Ottawa Condition A -> C"),
    'OTTAWA_A_TO_D': (['A'], ['D'], "Ottawa Condition A -> D"),
    'OTTAWA_B_TO_C': (['B'], ['C'], "Ottawa Condition B -> C"),
    'OTTAWA_B_TO_D': (['B'], ['D'], "Ottawa Condition B -> D"),
    'OTTAWA_C_TO_D': (['C'], ['D'], "Ottawa Condition C -> D"),
}

# PUT跨负载实验
PUT_CROSS_LOAD_TASKS = {
    'PUT_D1_TO_D2': ('D1', 'D2', "PUT 0N负载 -> 1800N负载"),
    'PUT_D2_TO_D1': ('D2', 'D1', "PUT 1800N负载 -> 0N负载"),
}