"""
增强版评估器 - 包含F1-Score、Precision、Recall、MMD等评估指标
以及关键物理特征的提取和可视化
"""

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class EnhancedEvaluator:
    """增强版评估器，提供全面的模型评估指标和可视化"""
    
    def __init__(self, num_classes: int, class_names: List[str] = None):
        self.num_classes = num_classes
        self.class_names = class_names or [f'Class_{i}' for i in range(num_classes)]
        self.results_history = []
        
    def compute_classification_metrics(self, 
                                      y_true: np.ndarray, 
                                      y_pred: np.ndarray,
                                      y_pred_proba: Optional[np.ndarray] = None,
                                      average: str = 'weighted') -> Dict[str, Any]:
        """
        计算全面的分类指标
        
        Args:
            y_true: 真实标签
            y_pred: 预测标签
            y_pred_proba: 预测概率 (可选，用于计算AUC-ROC)
            average: 多分类平均策略 ('micro', 'macro', 'weighted')
        
        Returns:
            包含各种评估指标的字典
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average=average, zero_division=0),
            'recall': recall_score(y_true, y_pred, average=average, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, average=average, zero_division=0),
        }
        
        # 计算AUC-ROC（如果提供了预测概率）
        if y_pred_proba is not None:
            try:
                # 对于多分类问题，使用OvR策略计算macro平均AUC
                from sklearn.preprocessing import label_binarize
                y_true_bin = label_binarize(y_true, classes=np.arange(self.num_classes))
                if y_pred_proba.ndim == 1:
                    # 二分类情况
                    metrics['auc_roc'] = roc_auc_score(y_true, y_pred_proba)
                else:
                    # 多分类情况
                    metrics['auc_roc'] = roc_auc_score(y_true_bin, y_pred_proba, multi_class='ovr', average='macro')
            except Exception as e:
                print(f"Warning: Could not compute AUC-ROC: {e}")
                metrics['auc_roc'] = 0.0
        else:
            metrics['auc_roc'] = 0.0
        
        # 计算每个类别的指标
        precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
        recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
        f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
        
        metrics['per_class'] = {
            'precision': {self.class_names[i]: float(p) for i, p in enumerate(precision_per_class)},
            'recall': {self.class_names[i]: float(r) for i, r in enumerate(recall_per_class)},
            'f1_score': {self.class_names[i]: float(f) for i, f in enumerate(f1_per_class)}
        }
        
        # 计算混淆矩阵
        metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred)
        
        # 生成详细的分类报告
        metrics['classification_report'] = classification_report(
            y_true, y_pred, 
            target_names=self.class_names,
            output_dict=True
        )
        
        return metrics
    
    def compute_mmd_distance(self, 
                           source_features: torch.Tensor,
                           target_features: torch.Tensor,
                           kernel_bandwidths: List[float] = None) -> float:
        """
        计算Maximum Mean Discrepancy (MMD)距离
        
        Args:
            source_features: 源域特征 [N_s, D]
            target_features: 目标域特征 [N_t, D]
            kernel_bandwidths: 高斯核带宽列表
        
        Returns:
            MMD距离值
        """
        if kernel_bandwidths is None:
            kernel_bandwidths = [0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0]
        
        n_source = source_features.shape[0]
        n_target = target_features.shape[0]
        
        # 计算源域内核矩阵
        source_kernel = self._compute_multi_kernel(source_features, source_features, kernel_bandwidths)
        
        # 计算目标域内核矩阵
        target_kernel = self._compute_multi_kernel(target_features, target_features, kernel_bandwidths)
        
        # 计算跨域核矩阵
        cross_kernel = self._compute_multi_kernel(source_features, target_features, kernel_bandwidths)
        
        # 计算MMD
        mmd = (source_kernel.sum() / (n_source * n_source) +
               target_kernel.sum() / (n_target * n_target) -
               2 * cross_kernel.sum() / (n_source * n_target))
        
        return float(mmd)
    
    def _compute_multi_kernel(self, x: torch.Tensor, y: torch.Tensor, 
                            bandwidths: List[float]) -> torch.Tensor:
        """计算多核组合"""
        kernels = []
        for bandwidth in bandwidths:
            # 计算高斯核
            dist = torch.cdist(x, y, p=2) ** 2
            kernel = torch.exp(-dist / (2 * bandwidth ** 2))
            kernels.append(kernel)
        return torch.stack(kernels).mean(dim=0)
    
    def extract_key_physical_features(self, signal: np.ndarray, 
                                     sampling_rate: int = 12000) -> Dict[str, float]:
        """
        提取关键物理特征
        
        Args:
            signal: 输入信号
            sampling_rate: 采样率
        
        Returns:
            关键物理特征字典
        """
        features = {}
        
        # 时域特征
        features['kurtosis'] = float(self._compute_kurtosis(signal))
        features['crest_factor'] = float(self._compute_crest_factor(signal))
        features['peak_value'] = float(np.max(np.abs(signal)))
        features['rms'] = float(np.sqrt(np.mean(signal ** 2)))
        features['impact_factor'] = float(features['peak_value'] / features['rms'])
        
        # 频域特征（需要FFT）
        fft_vals = np.fft.rfft(signal)
        fft_freqs = np.fft.rfftfreq(len(signal), 1/sampling_rate)
        fft_magnitude = np.abs(fft_vals)
        
        # 故障特征频率能量（示例值，实际应根据轴承参数计算）
        bpfo_freq = 89.5  # 外圈故障特征频率 (Hz)
        bpfi_freq = 134.8  # 内圈故障特征频率 (Hz)
        bsf_freq = 59.3   # 滚动体故障特征频率 (Hz)
        
        features['bpfo_energy'] = self._compute_freq_band_energy(
            fft_magnitude, fft_freqs, bpfo_freq - 10, bpfo_freq + 10
        )
        features['bpfi_energy'] = self._compute_freq_band_energy(
            fft_magnitude, fft_freqs, bpfi_freq - 10, bpfi_freq + 10
        )
        features['bsf_energy'] = self._compute_freq_band_energy(
            fft_magnitude, fft_freqs, bsf_freq - 10, bsf_freq + 10
        )
        
        # 冲击复杂度（基于包络分析）
        envelope = np.abs(signal)
        features['impact_complexity'] = float(np.std(envelope) / np.mean(envelope))
        
        return features
    
    def _compute_kurtosis(self, signal: np.ndarray) -> float:
        """计算峭度"""
        mean = np.mean(signal)
        std = np.std(signal)
        if std == 0:
            return 0
        return np.mean(((signal - mean) / std) ** 4)
    
    def _compute_crest_factor(self, signal: np.ndarray) -> float:
        """计算峰值因子"""
        peak = np.max(np.abs(signal))
        rms = np.sqrt(np.mean(signal ** 2))
        return peak / rms if rms > 0 else 0
    
    def _compute_freq_band_energy(self, fft_magnitude: np.ndarray, 
                                 freqs: np.ndarray, 
                                 low_freq: float, 
                                 high_freq: float) -> float:
        """计算特定频带的能量"""
        mask = (freqs >= low_freq) & (freqs <= high_freq)
        return float(np.sum(fft_magnitude[mask] ** 2))
    
    def visualize_metrics_comparison(self, results: Dict[str, Any], 
                                    save_path: str = None):
        """
        可视化评估指标对比
        
        Args:
            results: 评估结果字典
            save_path: 保存路径
        """
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        
        # 1. 总体指标条形图
        ax = axes[0, 0]
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        values = [results['accuracy'], results['precision'], 
                 results['recall'], results['f1_score']]
        colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']
        bars = ax.bar(metrics, values, color=colors, edgecolor='black', linewidth=1.5)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Overall Classification Metrics', fontsize=14, fontweight='bold')
        ax.set_ylim([0, 1.1])
        ax.grid(True, alpha=0.3)
        
        # 添加数值标签
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                   f'{val:.3f}', ha='center', va='bottom', fontsize=10)
        
        # 2. 每类F1-Score对比
        ax = axes[0, 1]
        per_class_f1 = results['per_class']['f1_score']
        classes = list(per_class_f1.keys())
        f1_values = list(per_class_f1.values())
        colors_class = plt.cm.Set3(np.linspace(0, 1, len(classes)))
        bars = ax.bar(classes, f1_values, color=colors_class, edgecolor='black', linewidth=1.5)
        ax.set_ylabel('F1-Score', fontsize=12)
        ax.set_title('Per-Class F1-Score', fontsize=14, fontweight='bold')
        ax.set_ylim([0, 1.1])
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis='x', rotation=45)
        
        for bar, val in zip(bars, f1_values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                   f'{val:.3f}', ha='center', va='bottom', fontsize=10)
        
        # 3. Precision-Recall对比
        ax = axes[0, 2]
        precision_values = list(results['per_class']['precision'].values())
        recall_values = list(results['per_class']['recall'].values())
        x = np.arange(len(classes))
        width = 0.35
        bars1 = ax.bar(x - width/2, precision_values, width, label='Precision', 
                      color='#4A90E2', edgecolor='black', linewidth=1.5)
        bars2 = ax.bar(x + width/2, recall_values, width, label='Recall', 
                      color='#7FBA00', edgecolor='black', linewidth=1.5)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Precision vs Recall by Class', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(classes, rotation=45)
        ax.legend()
        ax.set_ylim([0, 1.1])
        ax.grid(True, alpha=0.3)
        
        # 4. 混淆矩阵热图
        ax = axes[1, 0]
        cm = results['confusion_matrix']
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=classes, yticklabels=classes,
                   cbar_kws={'label': 'Count'}, ax=ax)
        ax.set_xlabel('Predicted', fontsize=12)
        ax.set_ylabel('True', fontsize=12)
        ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
        
        # 5. MMD距离可视化（如果有的话）
        if 'mmd_distance' in results:
            ax = axes[1, 1]
            epochs = range(len(results['mmd_distance']))
            ax.plot(epochs, results['mmd_distance'], 'b-', linewidth=2, marker='o')
            ax.set_xlabel('Epoch', fontsize=12)
            ax.set_ylabel('MMD Distance', fontsize=12)
            ax.set_title('Domain Discrepancy (MMD) over Training', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3)
        else:
            axes[1, 1].axis('off')
        
        # 6. 类别分布饼图
        ax = axes[1, 2]
        if 'class_distribution' in results:
            sizes = list(results['class_distribution'].values())
            explode = [0.1 if s == max(sizes) else 0 for s in sizes]
            ax.pie(sizes, explode=explode, labels=classes, autopct='%1.1f%%',
                  colors=colors_class, shadow=True, startangle=90)
            ax.set_title('Class Distribution', fontsize=14, fontweight='bold')
        else:
            axes[1, 2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"评估指标图表已保存至: {save_path}")
        
        plt.show()
        
    def visualize_physical_features(self, 
                                   features_by_class: Dict[str, Dict[str, List[float]]],
                                   save_path: str = None):
        """
        可视化不同故障类别的物理特征响应
        
        Args:
            features_by_class: 按类别组织的特征字典
            save_path: 保存路径
        """
        fig = plt.figure(figsize=(20, 12))
        
        # 选择关键特征
        key_features = ['kurtosis', 'bpfo_energy', 'bpfi_energy', 
                       'impact_complexity', 'crest_factor']
        
        # 准备数据
        classes = list(features_by_class.keys())
        n_classes = len(classes)
        n_features = len(key_features)
        
        # 1. 条形图对比
        ax1 = plt.subplot(2, 3, 1)
        bar_width = 0.8 / n_classes
        colors = plt.cm.Set3(np.linspace(0, 1, n_classes))
        
        for i, cls in enumerate(classes):
            positions = np.arange(n_features) + i * bar_width
            values = [np.mean(features_by_class[cls][feat]) 
                     for feat in key_features]
            ax1.bar(positions, values, bar_width, label=cls, 
                   color=colors[i], edgecolor='black', linewidth=1)
        
        ax1.set_xlabel('Physical Features', fontsize=12)
        ax1.set_ylabel('Feature Value', fontsize=12)
        ax1.set_title('Physical Features Comparison by Fault Type', fontsize=14, fontweight='bold')
        ax1.set_xticks(np.arange(n_features) + bar_width * (n_classes - 1) / 2)
        ax1.set_xticklabels(key_features, rotation=45)
        ax1.legend(title='Fault Type')
        ax1.grid(True, alpha=0.3, axis='y')
        
        # 2. 雷达图
        ax2 = plt.subplot(2, 3, 2, projection='polar')
        angles = np.linspace(0, 2 * np.pi, n_features, endpoint=False).tolist()
        angles += angles[:1]  # 闭合图形
        
        for i, cls in enumerate(classes):
            values = [np.mean(features_by_class[cls][feat]) 
                     for feat in key_features]
            # 归一化到0-1范围
            max_vals = [max([np.mean(features_by_class[c][f]) 
                            for c in classes]) for f in key_features]
            normalized_values = [v/m if m > 0 else 0 
                               for v, m in zip(values, max_vals)]
            normalized_values += normalized_values[:1]  # 闭合
            
            ax2.plot(angles, normalized_values, 'o-', linewidth=2, 
                    label=cls, color=colors[i])
            ax2.fill(angles, normalized_values, alpha=0.25, color=colors[i])
        
        ax2.set_xticks(angles[:-1])
        ax2.set_xticklabels(key_features)
        ax2.set_title('Feature Radar Chart (Normalized)', fontsize=14, fontweight='bold', pad=20)
        ax2.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        ax2.grid(True)
        
        # 3. 峭度分布箱线图
        ax3 = plt.subplot(2, 3, 3)
        kurtosis_data = [features_by_class[cls]['kurtosis'] for cls in classes]
        bp = ax3.boxplot(kurtosis_data, labels=classes, patch_artist=True)
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax3.set_xlabel('Fault Type', fontsize=12)
        ax3.set_ylabel('Kurtosis Value', fontsize=12)
        ax3.set_title('Kurtosis Distribution by Fault Type', fontsize=14, fontweight='bold')
        ax3.grid(True, alpha=0.3, axis='y')
        
        # 4. BPFO能量分布
        ax4 = plt.subplot(2, 3, 4)
        bpfo_data = [features_by_class[cls]['bpfo_energy'] for cls in classes]
        bp = ax4.boxplot(bpfo_data, labels=classes, patch_artist=True)
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax4.set_xlabel('Fault Type', fontsize=12)
        ax4.set_ylabel('BPFO Energy', fontsize=12)
        ax4.set_title('Outer Race Fault Energy Distribution', fontsize=14, fontweight='bold')
        ax4.grid(True, alpha=0.3, axis='y')
        
        # 5. BPFI能量分布
        ax5 = plt.subplot(2, 3, 5)
        bpfi_data = [features_by_class[cls]['bpfi_energy'] for cls in classes]
        bp = ax5.boxplot(bpfi_data, labels=classes, patch_artist=True)
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax5.set_xlabel('Fault Type', fontsize=12)
        ax5.set_ylabel('BPFI Energy', fontsize=12)
        ax5.set_title('Inner Race Fault Energy Distribution', fontsize=14, fontweight='bold')
        ax5.grid(True, alpha=0.3, axis='y')
        
        # 6. 冲击复杂度热图
        ax6 = plt.subplot(2, 3, 6)
        # 创建特征相关性矩阵
        feature_matrix = np.zeros((n_classes, n_features))
        for i, cls in enumerate(classes):
            for j, feat in enumerate(key_features):
                feature_matrix[i, j] = np.mean(features_by_class[cls][feat])
        
        # 归一化
        feature_matrix = (feature_matrix - feature_matrix.min(axis=0)) / \
                        (feature_matrix.max(axis=0) - feature_matrix.min(axis=0) + 1e-8)
        
        im = ax6.imshow(feature_matrix, aspect='auto', cmap='YlOrRd')
        ax6.set_xticks(np.arange(n_features))
        ax6.set_yticks(np.arange(n_classes))
        ax6.set_xticklabels(key_features, rotation=45)
        ax6.set_yticklabels(classes)
        ax6.set_title('Feature Intensity Heatmap (Normalized)', fontsize=14, fontweight='bold')
        
        # 添加数值
        for i in range(n_classes):
            for j in range(n_features):
                text = ax6.text(j, i, f'{feature_matrix[i, j]:.2f}',
                              ha="center", va="center", color="black", fontsize=9)
        
        plt.colorbar(im, ax=ax6)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"物理特征可视化已保存至: {save_path}")
        
        plt.show()
    
    def generate_comprehensive_report(self, 
                                     y_true: np.ndarray,
                                     y_pred: np.ndarray,
                                     features: np.ndarray = None,
                                     signals: np.ndarray = None,
                                     save_dir: str = None) -> Dict[str, Any]:
        """
        生成综合评估报告
        
        Args:
            y_true: 真实标签
            y_pred: 预测标签
            features: 特征向量（可选）
            signals: 原始信号（可选）
            save_dir: 保存目录
        
        Returns:
            综合报告字典
        """
        print("=" * 80)
        print("生成综合评估报告...")
        print("=" * 80)
        
        # 1. 计算分类指标
        metrics = self.compute_classification_metrics(y_true, y_pred)
        
        # 2. 打印关键指标
        print(f"\n📊 总体性能指标:")
        print(f"   - Accuracy:  {metrics['accuracy']:.4f}")
        print(f"   - Precision: {metrics['precision']:.4f}")
        print(f"   - Recall:    {metrics['recall']:.4f}")
        print(f"   - F1-Score:  {metrics['f1_score']:.4f}")
        
        print(f"\n📈 各类别F1-Score:")
        for cls, f1 in metrics['per_class']['f1_score'].items():
            print(f"   - {cls}: {f1:.4f}")
        
        # 3. 计算MMD（如果有特征）
        if features is not None:
            # 这里假设前一半是源域，后一半是目标域
            mid = len(features) // 2
            source_features = torch.tensor(features[:mid], dtype=torch.float32)
            target_features = torch.tensor(features[mid:], dtype=torch.float32)
            mmd_distance = self.compute_mmd_distance(source_features, target_features)
            metrics['mmd_distance'] = mmd_distance
            print(f"\n🎯 域适应指标:")
            print(f"   - MMD Distance: {mmd_distance:.6f}")
        
        # 4. 提取物理特征（如果有信号）
        if signals is not None and len(signals) > 0:
            print(f"\n🔧 物理特征分析:")
            features_by_class = {cls: {feat: [] for feat in 
                                      ['kurtosis', 'bpfo_energy', 'bpfi_energy', 
                                       'impact_complexity', 'crest_factor', 'bsf_energy']} 
                               for cls in self.class_names}
            
            for signal, label in zip(signals[:100], y_true[:100]):  # 采样分析
                physical_features = self.extract_key_physical_features(signal)
                class_name = self.class_names[label]
                for feat_name, feat_value in physical_features.items():
                    if feat_name in features_by_class[class_name]:
                        features_by_class[class_name][feat_name].append(feat_value)
            
            # 打印特征统计
            for cls in self.class_names:
                print(f"\n   {cls}:")
                print(f"     - 峭度均值: {np.mean(features_by_class[cls]['kurtosis']):.3f}")
                print(f"     - BPFO能量: {np.mean(features_by_class[cls]['bpfo_energy']):.3f}")
                print(f"     - BPFI能量: {np.mean(features_by_class[cls]['bpfi_energy']):.3f}")
            
            metrics['physical_features'] = features_by_class
        
        # 5. 生成可视化
        if save_dir:
            import os
            os.makedirs(save_dir, exist_ok=True)
            
            # 评估指标可视化
            metrics_plot_path = os.path.join(save_dir, 'evaluation_metrics.png')
            self.visualize_metrics_comparison(metrics, metrics_plot_path)
            
            # 物理特征可视化
            if 'physical_features' in metrics:
                features_plot_path = os.path.join(save_dir, 'physical_features.png')
                self.visualize_physical_features(metrics['physical_features'], 
                                                features_plot_path)
        
        print("\n" + "=" * 80)
        print("✅ 综合评估报告生成完成!")
        print("=" * 80)
        
        return metrics


# 使用示例函数
def demo_enhanced_evaluation():
    """演示增强评估功能"""
    # 模拟数据
    np.random.seed(42)
    n_samples = 1000
    n_classes = 4
    class_names = ['Normal', 'Inner_Race', 'Outer_Race', 'Ball']
    
    # 模拟预测结果（带一些错误）
    y_true = np.random.randint(0, n_classes, n_samples)
    y_pred = y_true.copy()
    # 添加10%的错误
    error_idx = np.random.choice(n_samples, int(n_samples * 0.1), replace=False)
    y_pred[error_idx] = np.random.randint(0, n_classes, len(error_idx))
    
    # 模拟特征
    features = np.random.randn(n_samples, 256)
    
    # 模拟信号
    signals = np.random.randn(100, 1024)  # 只用部分信号做演示
    
    # 创建评估器
    evaluator = EnhancedEvaluator(n_classes, class_names)
    
    # 生成综合报告
    report = evaluator.generate_comprehensive_report(
        y_true, y_pred, 
        features=features,
        signals=signals,
        save_dir='./evaluation_results'
    )
    
    return report


if __name__ == '__main__':
    demo_enhanced_evaluation()