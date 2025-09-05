"""
增强版可视化模块 - 包含所有学术论文所需的可视化功能
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import (
    roc_curve, auc, confusion_matrix, classification_report,
    precision_recall_curve, average_precision_score
)
from sklearn.preprocessing import label_binarize
from scipy import stats
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

# 设置全局绘图风格
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['axes.unicode_minus'] = False


class EnhancedVisualizer:
    """增强版可视化器 - 学术论文级别"""
    
    def __init__(self, save_dir: str, class_names: List[str] = None):
        """
        初始化增强可视化器
        
        Args:
            save_dir: 保存目录
            class_names: 类别名称列表
        """
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.class_names = class_names or ['Normal', 'Inner', 'Outer', 'Ball']
        self.n_classes = len(self.class_names)
        
    def plot_roc_curves(self, y_true: np.ndarray, y_prob: np.ndarray, 
                       title: str = "ROC Curves") -> str:
        """
        绘制ROC曲线和AUC值
        
        Args:
            y_true: 真实标签
            y_prob: 预测概率 [n_samples, n_classes]
            title: 图表标题
        
        Returns:
            保存路径
        """
        # 二值化标签
        y_true_bin = label_binarize(y_true, classes=np.arange(self.n_classes))
        
        # 计算每个类别的ROC曲线
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        
        for i in range(self.n_classes):
            fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_prob[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
        
        # 计算micro-average ROC
        fpr["micro"], tpr["micro"], _ = roc_curve(
            y_true_bin.ravel(), y_prob.ravel()
        )
        roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
        
        # 计算macro-average ROC
        all_fpr = np.unique(np.concatenate([fpr[i] for i in range(self.n_classes)]))
        mean_tpr = np.zeros_like(all_fpr)
        for i in range(self.n_classes):
            mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
        mean_tpr /= self.n_classes
        fpr["macro"] = all_fpr
        tpr["macro"] = mean_tpr
        roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])
        
        # 绘图
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # 左图：各类别ROC曲线
        colors = plt.cm.Set1(np.linspace(0, 1, self.n_classes))
        for i, color in enumerate(colors):
            ax1.plot(fpr[i], tpr[i], color=color, lw=2,
                    label=f'{self.class_names[i]} (AUC = {roc_auc[i]:.3f})')
        
        ax1.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Random')
        ax1.set_xlim([0.0, 1.0])
        ax1.set_ylim([0.0, 1.05])
        ax1.set_xlabel('False Positive Rate')
        ax1.set_ylabel('True Positive Rate')
        ax1.set_title('ROC Curves - Per Class')
        ax1.legend(loc="lower right")
        ax1.grid(True, alpha=0.3)
        
        # 右图：Micro和Macro平均ROC曲线
        ax2.plot(fpr["micro"], tpr["micro"], color='deeppink', lw=2,
                label=f'Micro-average (AUC = {roc_auc["micro"]:.3f})')
        ax2.plot(fpr["macro"], tpr["macro"], color='navy', lw=2,
                label=f'Macro-average (AUC = {roc_auc["macro"]:.3f})')
        ax2.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Random')
        ax2.set_xlim([0.0, 1.0])
        ax2.set_ylim([0.0, 1.05])
        ax2.set_xlabel('False Positive Rate')
        ax2.set_ylabel('True Positive Rate')
        ax2.set_title('ROC Curves - Average')
        ax2.legend(loc="lower right")
        ax2.grid(True, alpha=0.3)
        
        plt.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        save_path = os.path.join(self.save_dir, 'roc_curves.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        # 打印AUC汇总
        print(f"\nAUC Scores:")
        for i in range(self.n_classes):
            print(f"   {self.class_names[i]}: {roc_auc[i]:.4f}")
        print(f"   Micro-average: {roc_auc['micro']:.4f}")
        print(f"   Macro-average: {roc_auc['macro']:.4f}")
        
        return save_path
    
    def plot_performance_radar(self, metrics_dict: Dict[str, float], 
                              title: str = "Model Performance Radar") -> str:
        """
        绘制性能雷达图
        
        Args:
            metrics_dict: 包含各种指标的字典
            title: 图表标题
        
        Returns:
            保存路径
        """
        # 准备数据
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']
        values = [
            metrics_dict.get('accuracy', 0),
            metrics_dict.get('precision', 0),
            metrics_dict.get('recall', 0),
            metrics_dict.get('f1_score', 0),
            metrics_dict.get('auc_roc', 0)
        ]
        
        # 创建雷达图
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
        values += values[:1]  # 闭合图形
        angles += angles[:1]
        
        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))
        
        # 绘制雷达图
        ax.plot(angles, values, 'o-', linewidth=2, color='#FF6B6B', label='Performance')
        ax.fill(angles, values, alpha=0.25, color='#FF6B6B')
        
        # 设置刻度和标签
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([])  # 不显示默认标签，使用自定义标签
        ax.set_ylim(0, 1.2)  # 扩大范围以容纳标签
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], size=10)
        ax.grid(True, linestyle='--', alpha=0.7)
        
        # 添加数值标签（调整位置避免重叠）
        for angle, value, metric in zip(angles[:-1], values[:-1], metrics):
            # 根据角度调整文本位置
            radius_offset = 0.12 if value < 0.9 else 0.08
            # 将数值标签放在雷达线外侧
            label_radius = min(value + radius_offset, 1.15)
            ax.text(angle, label_radius, f'{metric}\n{value:.3f}', 
                   ha='center', va='center', size=9, weight='bold')
        
        ax.set_title(title, size=14, weight='bold', pad=20)
        
        save_path = os.path.join(self.save_dir, 'performance_radar.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return save_path
    
    def plot_cross_domain_transfer_matrix(self, transfer_results: Dict[str, Dict[str, float]],
                                         datasets: List[str] = None) -> str:
        """
        绘制跨域迁移矩阵热图
        
        Args:
            transfer_results: 迁移结果字典 {source_target: {'accuracy': value}}
            datasets: 数据集名称列表
        
        Returns:
            保存路径
        """
        if datasets is None:
            datasets = ['CWRU', 'JNU', 'Ottawa']
        
        n_datasets = len(datasets)
        matrix = np.zeros((n_datasets, n_datasets))
        
        # 填充矩阵
        for i, source in enumerate(datasets):
            for j, target in enumerate(datasets):
                if i == j:
                    # 同域结果
                    key = f"{source}_{source}"
                else:
                    # 跨域结果
                    key = f"{source}_{target}"
                
                if key in transfer_results:
                    matrix[i, j] = transfer_results[key].get('accuracy', 0)
                else:
                    matrix[i, j] = np.nan
        
        # 创建图表
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # 创建掩码隐藏NaN值
        mask = np.isnan(matrix)
        
        # 绘制热图
        sns.heatmap(matrix, annot=True, fmt='.2%', cmap='RdYlGn', 
                   vmin=0, vmax=1, center=0.5,
                   xticklabels=datasets, yticklabels=datasets,
                   mask=mask, cbar_kws={'label': 'Accuracy'},
                   linewidths=1, linecolor='gray', ax=ax)
        
        ax.set_xlabel('Target Domain', fontsize=12, weight='bold')
        ax.set_ylabel('Source Domain', fontsize=12, weight='bold')
        ax.set_title('Cross-Domain Transfer Performance Matrix', fontsize=14, weight='bold')
        
        # 添加对角线标记
        for i in range(n_datasets):
            ax.add_patch(plt.Rectangle((i, i), 1, 1, fill=False, 
                                      edgecolor='blue', lw=3))
        
        plt.tight_layout()
        
        save_path = os.path.join(self.save_dir, 'transfer_matrix.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return save_path
    
    def plot_feature_importance_detailed(self, feature_names: List[str], 
                                        importance_scores: np.ndarray,
                                        top_k: int = 15) -> str:
        """
        绘制详细的特征重要性图（23个物理特征）
        
        Args:
            feature_names: 特征名称列表
            importance_scores: 重要性分数
            top_k: 显示前k个最重要的特征
        
        Returns:
            保存路径
        """
        # 排序并选择top_k
        indices = np.argsort(importance_scores)[::-1][:top_k]
        top_features = [feature_names[i] for i in indices]
        top_scores = importance_scores[indices]
        
        # 创建图表
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # 左图：条形图
        colors = plt.cm.Spectral(np.linspace(0.3, 0.9, top_k))
        bars = ax1.barh(range(top_k), top_scores, color=colors)
        ax1.set_yticks(range(top_k))
        ax1.set_yticklabels(top_features)
        ax1.set_xlabel('Importance Score', fontsize=11)
        ax1.set_title(f'Top {top_k} Most Important Features', fontsize=12, weight='bold')
        ax1.grid(True, axis='x', alpha=0.3)
        
        # 添加数值标签
        for i, (bar, score) in enumerate(zip(bars, top_scores)):
            ax1.text(score + 0.001, bar.get_y() + bar.get_height()/2, 
                    f'{score:.3f}', va='center', fontsize=9)
        
        # 右图：按域分组的饼图
        domain_importance = {
            'Time Domain': 0,
            'Frequency Domain': 0,
            'Time-Frequency': 0
        }
        
        # 假设特征名称包含域信息
        for name, score in zip(feature_names, importance_scores):
            if 'freq' in name.lower() or 'fft' in name.lower():
                domain_importance['Frequency Domain'] += score
            elif 'wavelet' in name.lower() or 'emd' in name.lower():
                domain_importance['Time-Frequency'] += score
            else:
                domain_importance['Time Domain'] += score
        
        # 归一化
        total = sum(domain_importance.values())
        if total > 0:
            domain_importance = {k: v/total for k, v in domain_importance.items()}
        
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
        wedges, texts, autotexts = ax2.pie(
            domain_importance.values(), 
            labels=domain_importance.keys(),
            colors=colors, autopct='%1.1f%%',
            startangle=90, explode=[0.05, 0.05, 0.05]
        )
        
        ax2.set_title('Feature Importance by Domain', fontsize=12, weight='bold')
        
        plt.suptitle('Physical Feature Importance Analysis', fontsize=14, weight='bold')
        plt.tight_layout()
        
        save_path = os.path.join(self.save_dir, 'feature_importance_detailed.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return save_path
    
    def plot_training_comparison(self, traditional_history: Dict, 
                                progressive_history: Dict) -> str:
        """
        绘制三阶段训练与传统训练的对比
        
        Args:
            traditional_history: 传统训练历史
            progressive_history: 三阶段训练历史
        
        Returns:
            保存路径
        """
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # 损失对比
        ax = axes[0, 0]
        if 'loss' in traditional_history:
            ax.plot(traditional_history['loss'], 'b-', label='Traditional', linewidth=2)
        if 'loss' in progressive_history:
            ax.plot(progressive_history['loss'], 'r--', label='Three-Stage', linewidth=2)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title('Training Loss Comparison')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 准确率对比
        ax = axes[0, 1]
        if 'accuracy' in traditional_history:
            ax.plot(traditional_history['accuracy'], 'b-', label='Traditional', linewidth=2)
        if 'accuracy' in progressive_history:
            ax.plot(progressive_history['accuracy'], 'r--', label='Three-Stage', linewidth=2)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Accuracy')
        ax.set_title('Training Accuracy Comparison')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 收敛速度分析
        ax = axes[1, 0]
        # 计算达到90%准确率所需的epoch数
        def find_convergence_epoch(accuracy, threshold=0.9):
            for i, acc in enumerate(accuracy):
                if acc >= threshold:
                    return i
            return len(accuracy)
        
        if 'accuracy' in traditional_history and 'accuracy' in progressive_history:
            trad_conv = find_convergence_epoch(traditional_history['accuracy'])
            prog_conv = find_convergence_epoch(progressive_history['accuracy'])
            
            categories = ['Traditional', 'Three-Stage']
            convergence_epochs = [trad_conv, prog_conv]
            colors = ['blue', 'red']
            
            bars = ax.bar(categories, convergence_epochs, color=colors, alpha=0.7)
            ax.set_ylabel('Epochs to 90% Accuracy')
            ax.set_title('Convergence Speed Comparison')
            
            # 添加数值标签
            for bar, val in zip(bars, convergence_epochs):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                       str(val), ha='center', fontsize=11, weight='bold')
            
            # 显示加速比
            speedup = trad_conv / prog_conv if prog_conv > 0 else 1
            ax.text(0.5, max(convergence_epochs) * 0.8, 
                   f'Speedup: {speedup:.2f}x', 
                   ha='center', fontsize=12, weight='bold',
                   bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.3))
        
        # 最终性能对比
        ax = axes[1, 1]
        if 'accuracy' in traditional_history and 'accuracy' in progressive_history:
            final_metrics = {
                'Traditional': {
                    'Final Acc': traditional_history['accuracy'][-1],
                    'Best Acc': max(traditional_history['accuracy']),
                    'Stability': 1 - np.std(traditional_history['accuracy'][-10:])
                },
                'Three-Stage': {
                    'Final Acc': progressive_history['accuracy'][-1],
                    'Best Acc': max(progressive_history['accuracy']),
                    'Stability': 1 - np.std(progressive_history['accuracy'][-10:])
                }
            }
            
            metrics = ['Final Acc', 'Best Acc', 'Stability']
            x = np.arange(len(metrics))
            width = 0.35
            
            trad_values = [final_metrics['Traditional'][m] for m in metrics]
            prog_values = [final_metrics['Three-Stage'][m] for m in metrics]
            
            ax.bar(x - width/2, trad_values, width, label='Traditional', color='blue', alpha=0.7)
            ax.bar(x + width/2, prog_values, width, label='Three-Stage', color='red', alpha=0.7)
            
            ax.set_ylabel('Value')
            ax.set_title('Final Performance Comparison')
            ax.set_xticks(x)
            ax.set_xticklabels(metrics)
            ax.legend()
            ax.set_ylim([0, 1.1])
        
        plt.suptitle('Three-Stage vs Traditional Training', fontsize=14, weight='bold')
        plt.tight_layout()
        
        save_path = os.path.join(self.save_dir, 'training_comparison.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return save_path
    
    def plot_statistical_significance(self, results1: List[float], results2: List[float],
                                     labels: Tuple[str, str] = ('Method 1', 'Method 2')) -> str:
        """
        绘制统计显著性分析
        
        Args:
            results1: 方法1的多次实验结果
            results2: 方法2的多次实验结果
            labels: 两种方法的标签
        
        Returns:
            保存路径
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # 箱线图对比
        ax = axes[0]
        box_data = [results1, results2]
        bp = ax.boxplot(box_data, labels=labels, patch_artist=True)
        colors = ['lightblue', 'lightcoral']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
        ax.set_ylabel('Accuracy')
        ax.set_title('Distribution Comparison')
        ax.grid(True, alpha=0.3)
        
        # 添加均值标记
        means = [np.mean(results1), np.mean(results2)]
        ax.plot([1, 2], means, 'D', color='red', markersize=8, label='Mean')
        ax.legend()
        
        # 进行t检验
        t_stat, p_value = stats.ttest_ind(results1, results2)
        significance = "Significant" if p_value < 0.05 else "Not Significant"
        
        ax.text(1.5, min(min(results1), min(results2)) - 0.05,
               f'p-value: {p_value:.4f}\n{significance}',
               ha='center', fontsize=10,
               bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.3))
        
        # 小提琴图
        ax = axes[1]
        parts = ax.violinplot([results1, results2], positions=[1, 2], 
                             showmeans=True, showmedians=True, showextrema=True)
        colors = ['lightblue', 'lightcoral']
        for pc, color in zip(parts['bodies'], colors):
            pc.set_facecolor(color)
            pc.set_alpha(0.7)
        ax.set_xticks([1, 2])
        ax.set_xticklabels(labels)
        ax.set_ylabel('Accuracy')
        ax.set_title('Density Distribution')
        ax.grid(True, alpha=0.3)
        
        # 效应量分析
        ax = axes[2]
        # 计算Cohen's d
        pooled_std = np.sqrt((np.std(results1)**2 + np.std(results2)**2) / 2)
        cohens_d = (np.mean(results2) - np.mean(results1)) / pooled_std
        
        # 可视化效应量
        categories = ['Effect Size']
        ax.barh(categories, [abs(cohens_d)], color='green' if cohens_d > 0 else 'red', alpha=0.7)
        ax.set_xlabel("Cohen's d")
        ax.set_title('Effect Size Analysis')
        ax.axvline(x=0.2, color='gray', linestyle='--', label='Small')
        ax.axvline(x=0.5, color='gray', linestyle='--', label='Medium')
        ax.axvline(x=0.8, color='gray', linestyle='--', label='Large')
        ax.legend()
        
        # 添加解释文本
        effect_interpretation = (
            "Negligible" if abs(cohens_d) < 0.2 else
            "Small" if abs(cohens_d) < 0.5 else
            "Medium" if abs(cohens_d) < 0.8 else
            "Large"
        )
        ax.text(abs(cohens_d), 0, f'{cohens_d:.3f}\n({effect_interpretation})',
               ha='center', va='bottom', fontsize=10, weight='bold')
        
        plt.suptitle(f'Statistical Significance Analysis\nt={t_stat:.3f}, p={p_value:.4f}',
                    fontsize=14, weight='bold')
        plt.tight_layout()
        
        save_path = os.path.join(self.save_dir, 'statistical_significance.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return save_path
    
    def plot_feature_distribution(self, features: np.ndarray, labels: np.ndarray,
                                 feature_names: List[str] = None,
                                 n_features_to_show: int = 6) -> str:
        """
        绘制特征分布箱线图
        
        Args:
            features: 特征数组 [n_samples, n_features]
            labels: 标签数组 [n_samples]
            feature_names: 特征名称
            n_features_to_show: 显示的特征数量
        
        Returns:
            保存路径
        """
        if feature_names is None:
            feature_names = [f'Feature_{i}' for i in range(features.shape[1])]
        
        # 选择最具区分性的特征
        from sklearn.feature_selection import f_classif
        f_scores, _ = f_classif(features, labels)
        top_indices = np.argsort(f_scores)[::-1][:n_features_to_show]
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        
        for idx, feature_idx in enumerate(top_indices):
            ax = axes[idx]
            
            # 准备数据
            feature_data = []
            for class_idx in range(len(self.class_names)):
                class_mask = labels == class_idx
                feature_data.append(features[class_mask, feature_idx])
            
            # 绘制箱线图
            bp = ax.boxplot(feature_data, labels=self.class_names, patch_artist=True)
            
            # 设置颜色
            colors = plt.cm.Set3(np.linspace(0, 1, len(self.class_names)))
            for patch, color in zip(bp['boxes'], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            
            ax.set_title(f'{feature_names[feature_idx]}\n(F-score: {f_scores[feature_idx]:.2f})')
            ax.set_ylabel('Value')
            ax.grid(True, alpha=0.3)
            ax.tick_params(axis='x', rotation=45)
        
        plt.suptitle('Feature Distribution Analysis (Top 6 Discriminative Features)',
                    fontsize=14, weight='bold')
        plt.tight_layout()
        
        save_path = os.path.join(self.save_dir, 'feature_distribution.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return save_path


class AdaptiveUMAP:
    """自适应UMAP参数优化器"""
    
    @staticmethod
    def get_optimal_params(n_samples: int, n_features: int) -> Dict[str, Any]:
        """
        根据数据规模自动选择最优UMAP参数
        
        Args:
            n_samples: 样本数量
            n_features: 特征维度
        
        Returns:
            最优参数字典
        """
        # 基于样本数量调整n_neighbors
        if n_samples < 50:
            n_neighbors = min(5, n_samples - 1)
        elif n_samples < 200:
            n_neighbors = 10
        elif n_samples < 1000:
            n_neighbors = 15
        elif n_samples < 5000:
            n_neighbors = 30
        else:
            n_neighbors = 50
        
        # 基于特征维度调整min_dist
        if n_features < 10:
            min_dist = 0.05
        elif n_features < 50:
            min_dist = 0.1
        elif n_features < 100:
            min_dist = 0.15
        else:
            min_dist = 0.2
        
        # 基于样本密度调整metric
        density = n_samples / n_features if n_features > 0 else n_samples
        if density < 10:
            metric = 'euclidean'
        elif density < 50:
            metric = 'manhattan'
        else:
            metric = 'cosine'
        
        return {
            'n_neighbors': n_neighbors,
            'min_dist': min_dist,
            'n_components': 2,
            'metric': metric,
            'random_state': 42
        }


def split_enhanced_metrics_visualization(metrics: Dict[str, Any], save_dir: str) -> List[str]:
    """
    将拥挤的增强评估图表拆分成多个独立图表
    
    Args:
        metrics: 评估指标字典
        save_dir: 保存目录
    
    Returns:
        保存的文件路径列表
    """
    saved_files = []
    
    # 1. 总体指标对比图
    fig, ax = plt.subplots(figsize=(10, 6))
    metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    values = [metrics.get('accuracy', 0), metrics.get('precision', 0),
             metrics.get('recall', 0), metrics.get('f1_score', 0)]
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']
    
    bars = ax.bar(metrics_names, values, color=colors, edgecolor='black', linewidth=2)
    ax.set_ylabel('Score', fontsize=14)
    ax.set_title('Overall Classification Metrics', fontsize=16, fontweight='bold')
    ax.set_ylim([0, 1.1])
    ax.grid(True, alpha=0.3, axis='y')
    
    # 添加数值标签
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
               f'{val:.3f}', ha='center', va='bottom', fontsize=12, weight='bold')
    
    save_path = os.path.join(save_dir, 'overall_metrics.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    saved_files.append(save_path)
    
    # 2. 每类别性能详细对比
    if 'per_class' in metrics:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        per_class = metrics['per_class']
        classes = list(per_class['f1_score'].keys())
        
        # F1-Score
        ax = axes[0]
        f1_values = list(per_class['f1_score'].values())
        colors = plt.cm.Set3(np.linspace(0, 1, len(classes)))
        bars = ax.bar(classes, f1_values, color=colors, edgecolor='black', linewidth=1.5)
        ax.set_ylabel('F1-Score', fontsize=12)
        ax.set_title('Per-Class F1-Score', fontsize=14, fontweight='bold')
        ax.set_ylim([0, 1.1])
        ax.grid(True, alpha=0.3, axis='y')
        for bar, val in zip(bars, f1_values):
            # 调整标签位置：如果值接近1.0，放在柱子内部
            y_pos = bar.get_height() + 0.02 if val < 0.95 else bar.get_height() - 0.05
            va = 'bottom' if val < 0.95 else 'top'
            ax.text(bar.get_x() + bar.get_width()/2., y_pos,
                   f'{val:.3f}', ha='center', va=va, fontsize=10)
        
        # Precision
        ax = axes[1]
        precision_values = list(per_class['precision'].values())
        bars = ax.bar(classes, precision_values, color=colors, edgecolor='black', linewidth=1.5)
        ax.set_ylabel('Precision', fontsize=12)
        ax.set_title('Per-Class Precision', fontsize=14, fontweight='bold')
        ax.set_ylim([0, 1.1])
        ax.grid(True, alpha=0.3, axis='y')
        for bar, val in zip(bars, precision_values):
            # 调整标签位置：如果值接近1.0，放在柱子内部
            y_pos = bar.get_height() + 0.02 if val < 0.95 else bar.get_height() - 0.05
            va = 'bottom' if val < 0.95 else 'top'
            ax.text(bar.get_x() + bar.get_width()/2., y_pos,
                   f'{val:.3f}', ha='center', va=va, fontsize=10)
        
        # Recall
        ax = axes[2]
        recall_values = list(per_class['recall'].values())
        bars = ax.bar(classes, recall_values, color=colors, edgecolor='black', linewidth=1.5)
        ax.set_ylabel('Recall', fontsize=12)
        ax.set_title('Per-Class Recall', fontsize=14, fontweight='bold')
        ax.set_ylim([0, 1.1])
        ax.grid(True, alpha=0.3, axis='y')
        for bar, val in zip(bars, recall_values):
            # 调整标签位置：如果值接近1.0，放在柱子内部
            y_pos = bar.get_height() + 0.02 if val < 0.95 else bar.get_height() - 0.05
            va = 'bottom' if val < 0.95 else 'top'
            ax.text(bar.get_x() + bar.get_width()/2., y_pos,
                   f'{val:.3f}', ha='center', va=va, fontsize=10)
        
        plt.suptitle('Per-Class Performance Analysis', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        save_path = os.path.join(save_dir, 'per_class_metrics.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        saved_files.append(save_path)
    
    # 3. 混淆矩阵单独保存
    if 'confusion_matrix' in metrics:
        fig, ax = plt.subplots(figsize=(8, 8))
        cm = metrics['confusion_matrix']
        classes = metrics.get('class_names', [f'Class_{i}' for i in range(len(cm))])
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=classes, yticklabels=classes,
                   cbar_kws={'label': 'Count'}, ax=ax,
                   linewidths=1, linecolor='gray')
        ax.set_xlabel('Predicted Label', fontsize=12, weight='bold')
        ax.set_ylabel('True Label', fontsize=12, weight='bold')
        ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
        
        save_path = os.path.join(save_dir, 'confusion_matrix_enhanced.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        saved_files.append(save_path)
    
    return saved_files


# 导出
__all__ = [
    'EnhancedVisualizer',
    'AdaptiveUMAP',
    'split_enhanced_metrics_visualization'
]