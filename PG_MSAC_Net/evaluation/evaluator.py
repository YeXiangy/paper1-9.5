"""
评估模块 - 简化版，合并重复函数
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)
from sklearn.preprocessing import label_binarize
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional, Any
import warnings

plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


class ModelEvaluator:
    """统一的模型评估器"""

    def __init__(self, model: nn.Module, device: str = 'cuda'):
        self.model = model
        self.device = device
        self.model.to(device)

    def evaluate(self, test_loader, class_names: Optional[List[str]] = None) -> Dict[str, Any]:
        """评估模型性能"""
        self.model.eval()
        all_predictions = []
        all_labels = []
        all_probabilities = []

        with torch.no_grad():
            for batch_data, batch_labels in test_loader:
                batch_data = batch_data.to(self.device)
                batch_labels = batch_labels.to(self.device)

                outputs = self.model(batch_data)
                if isinstance(outputs, tuple):
                    logits = outputs[0]
                else:
                    logits = outputs

                probabilities = torch.softmax(logits, dim=1)
                predictions = torch.argmax(probabilities, dim=1)

                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(batch_labels.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())

        y_true = np.array(all_labels)
        y_pred = np.array(all_predictions)
        y_prob = np.array(all_probabilities)

        return compute_metrics(y_true, y_pred, y_prob, class_names)

    def cross_domain_evaluate(self, source_loader, target_loader,
                              class_names: Optional[List[str]] = None) -> Dict[str, Any]:
        """跨域评估"""
        source_metrics = self.evaluate(source_loader, class_names)
        target_metrics = self.evaluate(target_loader, class_names)

        source_metrics['domain_name'] = 'Source'
        target_metrics['domain_name'] = 'Target'

        domain_gap = source_metrics['accuracy'] - target_metrics['accuracy']
        transfer_ratio = target_metrics['accuracy'] / source_metrics['accuracy'] if source_metrics[
                                                                                        'accuracy'] > 0 else 0

        return {
            'source': source_metrics,
            'target': target_metrics,
            'domain_gap': domain_gap,
            'transfer_ratio': transfer_ratio
        }


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                    y_prob: Optional[np.ndarray] = None,
                    class_names: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    统一的指标计算函数 - 合并了原来的多个重复函数
    """
    # 基础指标
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)

    # 每类指标
    precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
    recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
    f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)

    # 混淆矩阵
    cm = confusion_matrix(y_true, y_pred)

    # 分类报告
    target_names = class_names if class_names else [f'Class_{i}' for i in range(len(np.unique(y_true)))]
    report = classification_report(y_true, y_pred, target_names=target_names, output_dict=True)

    # AUC-ROC计算（如果提供了概率）
    auc_roc = 0.0
    if y_prob is not None:
        try:
            n_classes = len(np.unique(y_true))
            if n_classes > 2:
                y_true_bin = label_binarize(y_true, classes=np.unique(y_true))
                auc_roc = roc_auc_score(y_true_bin, y_prob, average='weighted', multi_class='ovr')
            else:
                auc_roc = roc_auc_score(y_true, y_prob[:, 1])
        except Exception as e:
            warnings.warn(f"无法计算AUC-ROC: {e}")
            auc_roc = 0.0

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'auc_roc': auc_roc,
        'precision_per_class': precision_per_class,
        'recall_per_class': recall_per_class,
        'f1_per_class': f1_per_class,
        'confusion_matrix': cm,
        'classification_report': report,
        'class_names': target_names
    }


# 便捷函数
def evaluate_single_domain(model: nn.Module, test_loader,
                           class_names: Optional[List[str]] = None,
                           device: str = 'cuda') -> Dict[str, Any]:
    """评估单域模型性能"""
    evaluator = ModelEvaluator(model, device)
    return evaluator.evaluate(test_loader, class_names)


def evaluate_cross_domain(model: nn.Module, source_loader, target_loader,
                          class_names: Optional[List[str]] = None,
                          device: str = 'cuda') -> Dict[str, Any]:
    """评估跨域模型性能"""
    evaluator = ModelEvaluator(model, device)
    return evaluator.cross_domain_evaluate(source_loader, target_loader, class_names)


def plot_confusion_matrix(y_true, y_pred, class_names, save_path=None):
    """绘制混淆矩阵"""
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_roc_curves(y_true, y_prob, class_names, save_path=None):
    """绘制ROC曲线"""
    n_classes = len(class_names)

    if n_classes == 2:
        fpr, tpr, _ = roc_curve(y_true, y_prob[:, 1])
        auc_score = roc_auc_score(y_true, y_prob[:, 1])

        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, label=f'ROC curve (AUC = {auc_score:.2f})')
        plt.plot([0, 1], [0, 1], 'k--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend(loc="lower right")

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()


# 保持向后兼容
calculate_metrics = compute_metrics
calculate_metrics_simple = compute_metrics
CrossDomainEvaluator = ModelEvaluator


def get_metrics_summary(metrics_dict: Dict[str, Any]) -> str:
    """获取指标摘要"""
    return f"""
模型评估结果:
准确率: {metrics_dict['accuracy']:.4f}
精确率: {metrics_dict['precision']:.4f}
召回率: {metrics_dict['recall']:.4f}
F1分数: {metrics_dict['f1_score']:.4f}
AUC-ROC: {metrics_dict['auc_roc']:.4f}
"""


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