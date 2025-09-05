"""
工具模块
"""

from .universal_visualization import UniversalVisualizer, ExperimentVisualizer
from .checkpoint import CheckpointManager, save_checkpoint, load_checkpoint

__all__ = [
    'UniversalVisualizer',
    'ExperimentVisualizer',
    'CheckpointManager',
    'save_checkpoint',
    'load_checkpoint'
]

# 版本信息
__version__ = '1.0.0'
__description__ = 'Utility functions for PG-MSAC-Net project'

# 默认配置
DEFAULT_FIGURE_SIZE = (12, 8)
DEFAULT_DPI = 300
DEFAULT_FONT_SIZE = 12


def get_default_style():
    """获取默认的matplotlib样式设置"""
    return {
        'figure.figsize': DEFAULT_FIGURE_SIZE,
        'figure.dpi': DEFAULT_DPI,
        'font.size': DEFAULT_FONT_SIZE,
        'axes.titlesize': 14,
        'axes.labelsize': 12,
        'legend.fontsize': 10,
        'figure.titlesize': 16
    }