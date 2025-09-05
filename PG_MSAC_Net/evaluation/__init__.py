"""
Evaluation模块 - 修复导入问题版本
"""

# 安全的导入策略
try:
    from .evaluator import (
        ModelEvaluator,
        compute_metrics,
        evaluate_single_domain,
        evaluate_cross_domain,
        plot_confusion_matrix,
        plot_roc_curves,
        get_metrics_summary,
        # 向后兼容
        calculate_metrics,
        calculate_metrics_simple,
        CrossDomainEvaluator
    )
except ImportError:
    # 绝对导入备选方案
    import sys
    import os

    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    from evaluation.evaluator import (
        ModelEvaluator,
        compute_metrics,
        evaluate_single_domain,
        evaluate_cross_domain,
        plot_confusion_matrix,
        plot_roc_curves,
        get_metrics_summary,
        # 向后兼容
        calculate_metrics,
        calculate_metrics_simple,
        CrossDomainEvaluator
    )

__all__ = [
    'ModelEvaluator',
    'compute_metrics',
    'evaluate_single_domain',
    'evaluate_cross_domain',
    'plot_confusion_matrix',
    'plot_roc_curves',
    'get_metrics_summary',
    # 向后兼容
    'calculate_metrics',
    'calculate_metrics_simple',
    'CrossDomainEvaluator'
]

# 版本信息
__version__ = '2.0.0'
__description__ = 'Evaluation module for PG-MSAC-Net - Import Fixed'

# 支持的评估指标
SUPPORTED_METRICS = [
    'accuracy',
    'precision',
    'recall',
    'f1_score',
    'auc_roc',
    'confusion_matrix',
    'classification_report'
]

# 默认类别名称
DEFAULT_CLASS_NAMES = ['Normal', 'Inner_Race', 'Outer_Race', 'Ball']


def get_supported_metrics():
    """获取支持的评估指标列表"""
    return SUPPORTED_METRICS.copy()


def get_default_class_names():
    """获取默认类别名称"""
    return DEFAULT_CLASS_NAMES.copy()