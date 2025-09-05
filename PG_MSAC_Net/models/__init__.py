"""
Models module for PG-MSAC-Net - 正确的模块化设计
保持清晰的模块结构，避免循环导入
"""

# 按依赖顺序导入基础组件
from .MPIE import EnhancedMultiLevelPhysicalEncoder, AlignmentScheduler, SourceFeatureProtector
from .AMSCNN import AdaptiveMultiScaleCNN
from .MSGDA import FixedMSGDA, KurtosisMMD, DynamicKLWeight

# 导入主模型 - 确保在组件之后导入
try:
    from .PG_MSAC_Net import FixedPGMSACNet, create_fixed_pg_msac_net
except ImportError as e:
    print(f"️ Warning: Could not import main model: {e}")
    print(" Please ensure PG_MSAC_Net.py contains the main model class")
    # 创建占位符以避免导入错误
    FixedPGMSACNet = None
    create_fixed_pg_msac_net = None

# 向后兼容的别名
PG_MSAC_Net = FixedPGMSACNet if FixedPGMSACNet is not None else None
OptimizedPGMSACNet = FixedPGMSACNet if FixedPGMSACNet is not None else None
create_optimized_pg_msac_net = create_fixed_pg_msac_net if create_fixed_pg_msac_net is not None else None
create_pg_msac_net = create_fixed_pg_msac_net if create_fixed_pg_msac_net is not None else None

# 向后兼容的域适应器别名
ProgressiveMultiStatGuidedDomainAdapter = FixedMSGDA

__all__ = [
    # 核心组件（始终可用）
    'EnhancedMultiLevelPhysicalEncoder',
    'AdaptiveMultiScaleCNN',
    'FixedMSGDA',

    # 辅助组件
    'AlignmentScheduler',
    'SourceFeatureProtector',
    'KurtosisMMD',
    'DynamicKLWeight',

    # 主模型（如果可用）
    'FixedPGMSACNet',
    'create_fixed_pg_msac_net',

    # 向后兼容别名
    'PG_MSAC_Net',
    'OptimizedPGMSACNet',
    'create_optimized_pg_msac_net',
    'create_pg_msac_net',
    'ProgressiveMultiStatGuidedDomainAdapter'
]

# 过滤掉None值
__all__ = [name for name in __all__ if globals().get(name) is not None]

# 版本信息
__version__ = '2.2.1'
__description__ = 'Correctly structured PG-MSAC-Net models module'

print(f"Loaded PG-MSAC-Net Models v{__version__}")
if FixedPGMSACNet is not None:
    print(f"Main model FixedPGMSACNet loaded successfully")
else:
    print(f"Main model not available - please check PG_MSAC_Net.py")
print(f"Available components: {len([x for x in __all__ if globals().get(x) is not None])}")