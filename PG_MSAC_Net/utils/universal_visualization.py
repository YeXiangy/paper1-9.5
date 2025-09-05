

import os

os.environ['LOKY_MAX_CPU_COUNT'] = '1'

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import torch
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix
import itertools
from datetime import datetime
from typing import Dict, List, Any, Optional
import warnings
# 导入UMAP库
import umap

warnings.filterwarnings('ignore')

# (全局样式和配置保持不变)
plt.rcParams['figure.dpi'] = 600
plt.rcParams['axes.unicode_minus'] = False
font = {'family': 'serif', 'serif': 'Times New Roman', 'weight': 'normal', 'size': 16}
plt.rc('font', **font)
COLORS = ['black', 'red', 'blue', 'green', 'cyan', 'magenta', 'darkkhaki', 'gray', 'blueviolet', 'olive']
MARKERS = ['o', 's', '^', 'p', 'X', '*', '8', 'D', '+', '<']


class UniversalVisualizer:
    """通用可视化器 - UMAP集成版"""

    # __init__ 和其他辅助函数 (_extract_dataset_info_legacy, _build_cross_domain_info, _create_experiment_folder, clean_features_for_visualization) 保持不变
    def __init__(self, config):
        self.config = config
        if hasattr(config, 'get_visualization_config'):
            self.dataset_info = config.get_visualization_config()['dataset_info']
        else:
            self.dataset_info = self._extract_dataset_info_legacy(config)
        self.experiment_folder = self._create_experiment_folder()

    def _extract_dataset_info_legacy(self, config) -> Dict[str, Any]:
        try:
            cross_domain_info = self._build_cross_domain_info(config)
            return {
                'dataset_name': getattr(config.data, 'dataset_name', 'Unknown'),
                'data_root': getattr(config.data, 'data_root', ''),
                'num_classes': getattr(config.data, 'num_classes', 4),
                'class_names': getattr(config.data, 'class_names', []),
                'cross_domain_info': cross_domain_info,
                'target_shot': getattr(config.data, 'target_shot', 5)
            }
        except Exception:
            return {'dataset_name': 'Unknown', 'num_classes': 4,
                    'class_names': ['Class_0', 'Class_1', 'Class_2', 'Class_3'], 'cross_domain_info': 'Unknown',
                    'target_shot': 5}

    def _build_cross_domain_info(self, config) -> str:
        try:
            if hasattr(config, 'data') and hasattr(config.data, 'cross_domain_info') and config.data.cross_domain_info:
                return config.data.cross_domain_info
            dataset_type = getattr(config, 'dataset_type', 'Unknown').upper()
            if 'JNU' in dataset_type: return f"{getattr(config.data, 'source_speed', 0)}rpm to {getattr(config.data, 'target_speed', 0)}rpm"
            if 'SEU' in dataset_type: return f"{getattr(config.data, 'source_frequency', '20')}HZ-{getattr(config.data, 'source_load', '0')}V to {getattr(config.data, 'target_frequency', '30')}HZ-{getattr(config.data, 'target_load', '2')}V"
            if 'PU' in dataset_type: return f"{getattr(config.data, 'source_condition', '')} to {getattr(config.data, 'target_condition', '')}"
            if 'CWRU' in dataset_type: return f"{getattr(config.data, 'source_loads', ['0'])[0]}hp to {getattr(config.data, 'target_loads', ['3'])[0]}hp"
            if 'OTTAWA' in dataset_type: return f"Condition {getattr(config.data, 'source_conditions', ['A'])[0]} to {getattr(config.data, 'target_conditions', ['D'])[0]}"
            return "Unknown Domain Transfer"
        except Exception:
            return "Unknown Domain Transfer"

    def _create_experiment_folder(self) -> str:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        def clean_filename(text):
            return "".join([c for c in str(text) if c.isalpha() or c.isdigit() or c in ('_', '-')]).rstrip()

        simple_dataset = clean_filename(self.dataset_info['dataset_name'])
        clean_cross_domain = clean_filename(self.dataset_info['cross_domain_info'])
        folder_name = f"{simple_dataset}_{clean_cross_domain}_shot{self.dataset_info['target_shot']}_{timestamp}"
        base_viz_dir = os.path.join(self.config.results_dir, "visualizations")
        experiment_folder = os.path.join(base_viz_dir, folder_name)
        os.makedirs(experiment_folder, exist_ok=True)
        return experiment_folder

    def clean_features_for_visualization(self, features, labels, domains):
        if torch.is_tensor(features): features = features.detach().cpu().numpy()
        if torch.is_tensor(labels): labels = labels.detach().cpu().numpy()
        if torch.is_tensor(domains): domains = domains.detach().cpu().numpy()
        if np.isnan(features).any():
            print(" 检测到特征中的NaN值，正在清理...")
            valid_mask = ~np.isnan(features).any(axis=1)
            features_clean, labels_clean, domains_clean = features[valid_mask], labels[valid_mask], domains[valid_mask]
            if len(features_clean) < 10:
                col_means = np.nanmean(features, axis=0)
                return np.where(np.isnan(features), col_means, features), labels, domains
            return features_clean, labels_clean, domains_clean
        return features, labels, domains

    # plot_training_curves 和 plot_confusion_matrix 等其他绘图函数保持不变
    def plot_training_curves(self, train_history, val_history=None, target_history=None, show_best=True):
        # 增强版：支持显示目标域准确率
        try:
            if not train_history or 'loss' not in train_history or 'accuracy' not in train_history or not train_history[
                'loss'] or not train_history['accuracy']:
                return None
            epochs = np.arange(len(train_history['loss']))
            fig, subs = plt.subplots(2, figsize=(4, 7))
            subs[0].plot(epochs, train_history['loss'], color='green', linewidth=2, label='Source Training')
            if val_history and 'loss' in val_history and val_history['loss']:
                val_epochs = np.arange(1, len(val_history['loss']) + 1) * getattr(self.config.training,
                                                                                  'validation_interval', 5)
                subs[0].plot(val_epochs, val_history['loss'], color='red', linewidth=2, label='Source Test')
            subs[0].set_xlabel('Epoch', fontsize=16);
            subs[0].set_ylabel('Loss', fontsize=16);
            subs[0].legend(fontsize=13)
            train_acc_values = [acc * 100 for acc in train_history['accuracy']]
            subs[1].plot(epochs, train_acc_values, color='green', linewidth=2, label='Source Training')
            if val_history and 'accuracy' in val_history and val_history['accuracy']:
                val_acc_values = [acc * 100 for acc in val_history['accuracy']]
                subs[1].plot(val_epochs, val_acc_values, color='red', linewidth=2, label='Source Test')
            # 添加目标域准确率曲线
            if target_history and 'accuracy' in target_history and target_history['accuracy']:
                target_acc_values = [acc * 100 for acc in target_history['accuracy']]
                target_epochs = np.arange(len(target_acc_values))
                subs[1].plot(target_epochs, target_acc_values, color='blue', linewidth=2, 
                           linestyle='--', label='Target Domain', alpha=0.8)
            subs[1].set_xlabel('Epoch', fontsize=16);
            subs[1].set_ylabel('Acc. (%)', fontsize=16);
            subs[1].legend(fontsize=11, loc='lower right')
            plt.tight_layout()
            save_path = os.path.join(self.experiment_folder, 'convergence_curves.png')
            plt.savefig(save_path, dpi=600, bbox_inches='tight')
            plt.close()
            return save_path
        except Exception as e:
            print(f" Failed to save training curves: {e}")
            return None

    def plot_confusion_matrix(self, y_true, y_pred, domain_name=""):
        # (此函数代码保持不变)
        try:
            if y_true is None or y_pred is None or len(y_true) == 0: return None
            if torch.is_tensor(y_true): y_true = y_true.cpu().numpy()
            if torch.is_tensor(y_pred): y_pred = y_pred.cpu().numpy()
            class_names = self.dataset_info.get('class_names',
                                                [f'Class_{i}' for i in range(self.dataset_info['num_classes'])])
            cmtx = confusion_matrix(y_true, y_pred, labels=np.arange(len(class_names)))
            plt.figure(figsize=(4, 4));
            plt.imshow(cmtx, interpolation="nearest", cmap=plt.cm.Blues);
            plt.colorbar()
            tick_marks = np.arange(len(class_names));
            plt.xticks(tick_marks, class_names, rotation=90);
            plt.yticks(tick_marks, class_names)
            threshold = cmtx.max() / 2.0
            for i, j in itertools.product(range(cmtx.shape[0]), range(cmtx.shape[1])):
                plt.text(j, i, format(cmtx[i, j], "d"), horizontalalignment="center", verticalalignment='center',
                         color="white" if cmtx[i, j] > threshold else "black")
            plt.tight_layout();
            plt.ylabel("True label");
            plt.xlabel("Predicted label")
            filename = f"confusion_matrix_{domain_name}.png" if domain_name else "confusion_matrix.png"
            save_path = os.path.join(self.experiment_folder, filename)
            plt.savefig(save_path, dpi=600, bbox_inches='tight')
            plt.close()
            return save_path
        except Exception as e:
            print(f" Confusion matrix error ({domain_name}): {e}")
            return None

    # ==================== 核心修改点：将t-SNE替换为UMAP ====================
    def plot_umap_cluster(self, features, labels, domains):
        """绘制UMAP聚类图，以更好地保留全局结构"""
        try:
            # 数据清理和验证 (与原函数相同)
            if features is None or labels is None or domains is None: return None
            features, labels, domains = self.clean_features_for_visualization(features, labels, domains)
            if features.size == 0 or labels.size == 0 or domains.size == 0: return None
            n_samples, n_features = features.shape
            if n_samples < 5: return None
            if np.isinf(features).any(): features = np.nan_to_num(features, nan=0.0, posinf=1e6, neginf=-1e6)

            # PCA预处理 (可选，但推荐)
            if n_features > 50:
                print(f" High dimensional features ({n_features}D), applying PCA to 50D...")
                try:
                    pca_components = min(50, n_samples - 1)
                    pca = PCA(n_components=pca_components, random_state=42)
                    features_reduced = pca.fit_transform(features)
                except Exception as pca_error:
                    print(f" PCA failed: {pca_error}, using truncated features.")
                    features_reduced = features[:, :min(50, n_features)]
            else:
                features_reduced = features

            # UMAP降维 - 使用自适应参数
            print(" Computing UMAP embedding with adaptive parameters...")
            try:
                # 导入自适应UMAP参数优化器
                from utils.enhanced_visualization import AdaptiveUMAP
                
                # 获取最优参数
                optimal_params = AdaptiveUMAP.get_optimal_params(n_samples, features_reduced.shape[1])
                print(f"   Adaptive UMAP params: n_neighbors={optimal_params['n_neighbors']}, "
                      f"min_dist={optimal_params['min_dist']}, metric={optimal_params['metric']}")
                
                # 使用自适应参数创建UMAP
                reducer = umap.UMAP(**optimal_params)
                data_umap = reducer.fit_transform(features_reduced)
                print(f" UMAP completed: {data_umap.shape}")
            except ImportError:
                # 如果导入失败，使用默认参数
                print(" Using default UMAP parameters (enhanced_visualization not found)")
                reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=42)
                data_umap = reducer.fit_transform(features_reduced)
                print(f" UMAP completed: {data_umap.shape}")
            except Exception as umap_error:
                print(f" UMAP failed: {umap_error}")
                return None

            # 绘图 (与原函数逻辑相同)
            class_names = self.dataset_info.get('class_names',
                                                [f'Class_{i}' for i in range(self.dataset_info['num_classes'])])
            unique_labels = np.unique(labels)
            plt.figure(figsize=(6, 5))
            domain_markers = {0: 'o', 1: 'x'};
            domain_sizes = {0: 15, 1: 40};
            domain_names = {0: 'Source', 1: 'Target'}
            for label_val in unique_labels:
                class_name = class_names[int(label_val)] if int(label_val) < len(
                    class_names) else f'Class_{int(label_val)}'
                color = COLORS[int(label_val) % len(COLORS)]
                for domain_val, domain_name in domain_names.items():
                    mask = (labels == label_val) & (domains == domain_val)
                    if np.any(mask):
                        plt.scatter(data_umap[mask, 0], data_umap[mask, 1],
                                    s=domain_sizes[domain_val], c=color, marker=domain_markers[domain_val],
                                    alpha=0.7, label=f"{domain_name} - {class_name}")

            handles, labels_list = plt.gca().get_legend_handles_labels()
            by_label = dict(zip(labels_list, handles))
            plt.legend(by_label.values(), by_label.keys(), fontsize=8, loc='best', ncol=2)
            plt.title('Feature Visualization (Source & Target) using UMAP')  # 更新标题
            plt.xlabel("Dimension 1");
            plt.ylabel("Dimension 2")
            plt.tight_layout()

            # 保存图片
            save_path = os.path.join(self.experiment_folder, 'cluster_umap.png')  # 更新文件名
            plt.savefig(save_path, dpi=600, bbox_inches='tight')
            plt.close()
            print(f" UMAP visualization saved to: {save_path}")
            return save_path
        except Exception as e:
            print(f" Unexpected error in UMAP visualization: {e}")
            import traceback;
            traceback.print_exc()
            return None

    # plot_cross_domain_results 和 plot_physical_feature_importance 保持不变
    def plot_cross_domain_results(self, stats, all_results=None):
        # (此函数代码保持不变)
        try:
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))
            domains = ['Source Domain', 'Target Domain'];
            means = [stats['mean_source_accuracy'], stats['mean_target_accuracy']];
            stds = [stats['std_source_accuracy'], stats['std_target_accuracy']]
            ax1.bar(domains, [m * 100 for m in means], yerr=[s * 100 for s in stds], capsize=10,
                    color=['#4CAF50', '#FF9800']);
            ax1.set_title('Cross-Domain Performance Comparison');
            ax1.set_ylabel('Accuracy (%)');
            ax1.set_ylim(0, 100)
            if all_results and len(all_results) > 1:
                target_accs = [r['target_accuracy'] for r in all_results];
                trials = range(1, len(target_accs) + 1)
                ax3.plot(trials, [acc * 100 for acc in target_accs], 'o-', color='#FF9800');
                ax3.set_title('Target Accuracy Stability Across Trials');
                ax3.set_xlabel('Trial Number');
                ax3.set_ylabel('Target Accuracy (%)')
            else:
                ax3.text(0.5, 0.5, 'Single Trial Run', ha='center', va='center', transform=ax3.transAxes)
            ax4.axis('off');
            summary_text = f"Dataset: {self.dataset_info['dataset_name']}\nCross-Domain: {self.dataset_info['cross_domain_info']}\nTarget Accuracy: {stats['mean_target_accuracy']:.1%}"
            ax4.text(0.5, 0.5, summary_text, ha='center', va='center',
                     bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', alpha=0.8))
            plt.tight_layout()
            save_path = os.path.join(self.experiment_folder, 'cross_domain_analysis.png')
            plt.savefig(save_path, dpi=600, bbox_inches='tight')
            plt.close()
            return save_path
        except Exception as e:
            print(f" Cross-domain results error: {e}")
            return None

    def plot_physical_feature_importance(self, importance_dict):
        # (此函数代码保持不变)
        try:
            if not importance_dict: return None
            fig, ax1 = plt.subplots(1, 1, figsize=(6, 5))
            domain_names = ['Time Domain', 'Frequency Domain', 'Time-Frequency Domain']
            domain_values = [importance_dict.get('time_domain', 0), importance_dict.get('frequency_domain', 0),
                             importance_dict.get('time_frequency_domain', 0)]
            total = sum(domain_values)
            if total > 0:
                domain_values = [v / total for v in domain_values]
            else:
                domain_values = [1 / 3] * 3
            ax1.pie(domain_values, labels=domain_names, autopct='%1.1f%%', startangle=90)
            ax1.set_title('Physical Feature Domain Importance')
            plt.tight_layout()
            save_path = os.path.join(self.experiment_folder, 'physical_feature_importance.png')
            plt.savefig(save_path, dpi=600, bbox_inches='tight')
            plt.close()
            return save_path
        except Exception as e:
            print(f" Physical feature importance error: {e}")
            return None

    # =======================================================================

    def generate_all_visualizations(self, results_data):
        """生成所有可视化图表 - UMAP集成版"""
        generated_files = []
        print(f" Starting visualization generation...")

        # 1. 训练曲线（包含目标域准确率）
        if 'train_history' in results_data and results_data['train_history']:
            path = self.plot_training_curves(
                results_data['train_history'], 
                results_data.get('val_history'),
                results_data.get('target_history')  # 传递目标域历史
            )
            if path: generated_files.append(path)

        # 2. 跨域结果分析
        if 'stats' in results_data and results_data['stats']:
            path = self.plot_cross_domain_results(results_data['stats'], results_data.get('all_results'))
            if path: generated_files.append(path)

        # 3. 混淆矩阵
        if 'confusion_data' in results_data and results_data['confusion_data']:
            for domain, data in results_data['confusion_data'].items():
                if data and 'y_true' in data and 'y_pred' in data:
                    path = self.plot_confusion_matrix(data['y_true'], data['y_pred'], domain_name=domain)
                    if path: generated_files.append(path)

        # 4. UMAP聚类图
        print(" Generating UMAP cluster plot...")
        if 'tsne_data' in results_data and results_data['tsne_data']:  # 键名保持tsne_data以兼容旧代码
            umap_data = results_data['tsne_data']
            if all(k in umap_data for k in ['features', 'labels', 'domains']):
                # ==================== 核心修改点：调用新的UMAP函数 ====================
                path = self.plot_umap_cluster(umap_data['features'], umap_data['labels'], umap_data['domains'])
                if path:
                    generated_files.append(path)
                    print(f"    UMAP cluster plot generated")
                else:
                    print(f"    UMAP cluster plot failed")
            else:
                print("   ️ UMAP data missing required keys")
        else:
            print("   ️ No feature data for UMAP available")

        # 5. 物理特征重要性
        if 'physical_importance' in results_data and results_data['physical_importance']:
            path = self.plot_physical_feature_importance(results_data['physical_importance'])
            if path: generated_files.append(path)

        print(f"\n Visualization generation completed! {len(generated_files)} files created.")
        return generated_files


# (便捷函数和向后兼容的类保持不变)
def create_universal_visualizer(config):
    return UniversalVisualizer(config)


class ExperimentVisualizer(UniversalVisualizer):
    pass


__all__ = ['UniversalVisualizer', 'ExperimentVisualizer', 'create_universal_visualizer']