"""
实验日志记录模块 - 自动保存实验配置和结果
"""

import json
import csv
import os
from datetime import datetime
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np


class ExperimentLogger:
    """实验日志记录器，支持JSON和CSV格式"""
    
    def __init__(self, save_dir: str = './experiment_logs'):
        """
        初始化实验记录器
        
        Args:
            save_dir: 保存日志的目录
        """
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
        # 创建时间戳
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # CSV文件路径（用于累积记录）
        self.csv_path = os.path.join(save_dir, 'experiment_history.csv')
        
        # 初始化CSV文件（如果不存在）
        if not os.path.exists(self.csv_path):
            self._init_csv()
    
    def _init_csv(self):
        """初始化CSV文件头"""
        headers = [
            'timestamp', 'experiment_name', 'dataset', 'source_domain', 'target_domain',
            'num_classes', 'batch_size', 'learning_rate', 'epochs_trained', 'best_epoch',
            'source_accuracy', 'target_accuracy', 'f1_score', 'precision', 'recall',
            'auc_roc', 'training_time', 'model_params', 'notes'
        ]
        
        with open(self.csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
    
    def log_experiment(self, config: Dict[str, Any], results: Dict[str, Any], 
                      model_info: Optional[Dict[str, Any]] = None) -> str:
        """
        记录单次实验
        
        Args:
            config: 实验配置
            results: 实验结果
            model_info: 模型信息（参数量等）
        
        Returns:
            保存的JSON文件路径
        """
        # 构建实验记录
        experiment_record = {
            'timestamp': self.timestamp,
            'experiment_info': {
                'name': config.get('experiment_task', 'unknown'),
                'dataset': config.get('data', {}).get('dataset_name', 'unknown'),
                'source_domain': config.get('data', {}).get('source_domain', 'unknown'),
                'target_domain': config.get('data', {}).get('target_domain', 'unknown'),
                'num_classes': config.get('data', {}).get('num_classes', 0),
            },
            'training_config': {
                'batch_size': config.get('training', {}).get('batch_size', 0),
                'learning_rate': config.get('training', {}).get('base_lr', 0),
                'max_epochs': config.get('training', {}).get('max_epochs', 0),
                'patience': config.get('training', {}).get('patience', 0),
                'optimizer': config.get('training', {}).get('optimizer', 'unknown'),
            },
            'model_config': {
                'architecture': config.get('model', {}).get('name', 'unknown'),
                'mpie_dim': config.get('model', {}).get('mpie_output_dim', 0),
                'dropout': config.get('model', {}).get('dropout', 0),
                'parameters': model_info.get('total_params', 0) if model_info else 0,
                'flops': model_info.get('flops', 0) if model_info else 0,
            },
            'results': {
                'epochs_trained': results.get('total_epochs', 0),
                'best_epoch': results.get('best_epoch', 0),
                'training_time': results.get('training_time', 0),
                'source_accuracy': results.get('source_accuracy', 0),
                'target_accuracy': results.get('target_accuracy', 0),
                'f1_score': results.get('f1_score', 0),
                'precision': results.get('precision', 0),
                'recall': results.get('recall', 0),
                'auc_roc': results.get('auc_roc', 0),
                'confusion_matrix': results.get('confusion_matrix', []).tolist() if hasattr(
                    results.get('confusion_matrix', []), 'tolist') else results.get('confusion_matrix', []),
            },
            'per_class_metrics': results.get('per_class', {}),
            'training_history': {
                'train_loss': results.get('train_history', {}).get('loss', []),
                'train_acc': results.get('train_history', {}).get('accuracy', []),
                'val_loss': results.get('val_history', {}).get('loss', []),
                'val_acc': results.get('val_history', {}).get('accuracy', []),
                'target_acc': results.get('target_history', {}).get('accuracy', []),
            }
        }
        
        # 保存为JSON
        json_filename = f"experiment_{config.get('experiment_task', 'unknown')}_{self.timestamp}.json"
        json_path = os.path.join(self.save_dir, json_filename)
        
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(experiment_record, f, indent=2, ensure_ascii=False)
        
        print(f"📝 Experiment logged to: {json_path}")
        
        # 追加到CSV
        self._append_to_csv(experiment_record)
        
        return json_path
    
    def _append_to_csv(self, record: Dict[str, Any]):
        """将实验记录追加到CSV文件"""
        csv_row = {
            'timestamp': record['timestamp'],
            'experiment_name': record['experiment_info']['name'],
            'dataset': record['experiment_info']['dataset'],
            'source_domain': record['experiment_info']['source_domain'],
            'target_domain': record['experiment_info']['target_domain'],
            'num_classes': record['experiment_info']['num_classes'],
            'batch_size': record['training_config']['batch_size'],
            'learning_rate': record['training_config']['learning_rate'],
            'epochs_trained': record['results']['epochs_trained'],
            'best_epoch': record['results']['best_epoch'],
            'source_accuracy': record['results']['source_accuracy'],
            'target_accuracy': record['results']['target_accuracy'],
            'f1_score': record['results']['f1_score'],
            'precision': record['results']['precision'],
            'recall': record['results']['recall'],
            'auc_roc': record['results']['auc_roc'],
            'training_time': record['results']['training_time'],
            'model_params': record['model_config']['parameters'],
            'notes': ''
        }
        
        with open(self.csv_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=csv_row.keys())
            writer.writerow(csv_row)
    
    def load_history(self) -> pd.DataFrame:
        """加载历史实验记录"""
        if os.path.exists(self.csv_path):
            return pd.read_csv(self.csv_path)
        return pd.DataFrame()
    
    def get_best_experiment(self, metric: str = 'target_accuracy') -> Dict[str, Any]:
        """
        获取最佳实验记录
        
        Args:
            metric: 用于评判的指标
        
        Returns:
            最佳实验的记录
        """
        history = self.load_history()
        if history.empty:
            return {}
        
        best_idx = history[metric].idxmax()
        return history.iloc[best_idx].to_dict()
    
    def generate_report(self, save_path: Optional[str] = None) -> str:
        """
        生成实验报告
        
        Args:
            save_path: 报告保存路径
        
        Returns:
            报告内容
        """
        history = self.load_history()
        
        if history.empty:
            return "No experiments recorded yet."
        
        report = []
        report.append("="*80)
        report.append("EXPERIMENT HISTORY REPORT")
        report.append("="*80)
        report.append(f"\nTotal Experiments: {len(history)}")
        report.append(f"Date Range: {history['timestamp'].min()} - {history['timestamp'].max()}")
        
        # 统计信息
        report.append("\n" + "-"*40)
        report.append("PERFORMANCE STATISTICS")
        report.append("-"*40)
        
        metrics = ['source_accuracy', 'target_accuracy', 'f1_score', 'auc_roc']
        for metric in metrics:
            if metric in history.columns:
                report.append(f"\n{metric.replace('_', ' ').title()}:")
                report.append(f"  Mean: {history[metric].mean():.4f}")
                report.append(f"  Std:  {history[metric].std():.4f}")
                report.append(f"  Max:  {history[metric].max():.4f}")
                report.append(f"  Min:  {history[metric].min():.4f}")
        
        # 最佳实验
        report.append("\n" + "-"*40)
        report.append("BEST EXPERIMENTS")
        report.append("-"*40)
        
        for metric in ['target_accuracy', 'f1_score', 'auc_roc']:
            if metric in history.columns:
                best = self.get_best_experiment(metric)
                report.append(f"\nBest {metric.replace('_', ' ').title()}:")
                report.append(f"  Value: {best.get(metric, 0):.4f}")
                report.append(f"  Experiment: {best.get('experiment_name', 'unknown')}")
                report.append(f"  Timestamp: {best.get('timestamp', 'unknown')}")
        
        # 数据集分析
        report.append("\n" + "-"*40)
        report.append("DATASET ANALYSIS")
        report.append("-"*40)
        
        dataset_stats = history.groupby('dataset')['target_accuracy'].agg(['mean', 'std', 'max', 'count'])
        report.append(f"\n{dataset_stats.to_string()}")
        
        report_text = "\n".join(report)
        
        # 保存报告
        if save_path:
            with open(save_path, 'w', encoding='utf-8') as f:
                f.write(report_text)
            print(f"📊 Report saved to: {save_path}")
        else:
            save_path = os.path.join(self.save_dir, f"report_{self.timestamp}.txt")
            with open(save_path, 'w', encoding='utf-8') as f:
                f.write(report_text)
        
        return report_text


# 便捷函数
def create_experiment_logger(save_dir: str = './experiment_logs') -> ExperimentLogger:
    """创建实验记录器实例"""
    return ExperimentLogger(save_dir)