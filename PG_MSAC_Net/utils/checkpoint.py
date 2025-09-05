"""
模型检查点管理模块
"""

import os
import json
import torch
import torch.nn as nn
from datetime import datetime
from typing import Dict, Any, Optional, List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CheckpointManager:
    """检查点管理器"""

    def __init__(self, checkpoint_dir: str, max_checkpoints: int = 5,
                 save_best: bool = True, monitor_metric: str = 'accuracy'):
        self.checkpoint_dir = checkpoint_dir
        self.max_checkpoints = max_checkpoints
        self.save_best = save_best
        self.monitor_metric = monitor_metric

        os.makedirs(checkpoint_dir, exist_ok=True)

        self.best_metric = float('-inf') if monitor_metric in ['accuracy', 'f1_score'] else float('inf')
        self.best_epoch = 0
        self.checkpoint_history = []

        self._load_best_metric()

    def _load_best_metric(self):
        """加载已保存的最佳指标"""
        best_info_path = os.path.join(self.checkpoint_dir, 'best_model_info.json')
        if os.path.exists(best_info_path):
            try:
                with open(best_info_path, 'r') as f:
                    info = json.load(f)
                    self.best_metric = info.get('best_metric', self.best_metric)
                    self.best_epoch = info.get('best_epoch', 0)
            except Exception as e:
                logger.warning(f"Failed to load best metric info: {e}")

    def _save_best_metric(self):
        """保存最佳指标信息"""
        best_info = {
            'best_metric': self.best_metric,
            'best_epoch': self.best_epoch,
            'monitor_metric': self.monitor_metric,
            'timestamp': datetime.now().isoformat()
        }

        best_info_path = os.path.join(self.checkpoint_dir, 'best_model_info.json')
        with open(best_info_path, 'w') as f:
            json.dump(best_info, f, indent=2)

    def _is_better_metric(self, current_metric: float) -> bool:
        """判断当前指标是否更好"""
        if self.monitor_metric in ['accuracy', 'f1_score', 'precision', 'recall', 'auc']:
            return current_metric > self.best_metric
        else:
            return current_metric < self.best_metric

    def save_checkpoint(self, model: nn.Module, optimizer: torch.optim.Optimizer,
                        epoch: int, metrics: Dict[str, float],
                        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
                        extra_info: Optional[Dict[str, Any]] = None) -> str:
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'metrics': metrics,
            'timestamp': datetime.now().isoformat(),
            'model_class': model.__class__.__name__
        }

        if scheduler is not None:
            checkpoint['scheduler_state_dict'] = scheduler.state_dict()

        if extra_info is not None:
            checkpoint['extra_info'] = extra_info

        # 保存常规检查点
        checkpoint_filename = f'checkpoint_epoch_{epoch:03d}.pth'
        checkpoint_path = os.path.join(self.checkpoint_dir, checkpoint_filename)

        torch.save(checkpoint, checkpoint_path)
        logger.info(f"Saved checkpoint: {checkpoint_path}")

        # 更新检查点历史
        self.checkpoint_history.append({
            'epoch': epoch,
            'path': checkpoint_path,
            'metrics': metrics.copy(),
            'timestamp': checkpoint['timestamp']
        })

        # 检查是否为最佳模型
        if self.save_best and self.monitor_metric in metrics:
            current_metric = metrics[self.monitor_metric]
            if self._is_better_metric(current_metric):
                self.best_metric = current_metric
                self.best_epoch = epoch

                # 保存最佳模型
                best_model_path = os.path.join(self.checkpoint_dir, 'best_model.pth')
                torch.save(checkpoint, best_model_path)
                logger.info(f"New best model saved: {best_model_path} "
                            f"({self.monitor_metric}: {current_metric:.4f})")

                self._save_best_metric()

        # 保存最新模型
        latest_model_path = os.path.join(self.checkpoint_dir, 'latest_model.pth')
        torch.save(checkpoint, latest_model_path)

        # 清理旧的检查点
        self._cleanup_old_checkpoints()

        return checkpoint_path

    def _cleanup_old_checkpoints(self):
        """清理旧的检查点文件"""
        if len(self.checkpoint_history) > self.max_checkpoints:
            sorted_checkpoints = sorted(self.checkpoint_history, key=lambda x: x['epoch'])
            to_delete = sorted_checkpoints[:-self.max_checkpoints]

            for checkpoint_info in to_delete:
                try:
                    if os.path.exists(checkpoint_info['path']):
                        os.remove(checkpoint_info['path'])
                        logger.info(f"Removed old checkpoint: {checkpoint_info['path']}")
                except Exception as e:
                    logger.warning(f"Failed to remove checkpoint {checkpoint_info['path']}: {e}")

            self.checkpoint_history = sorted_checkpoints[-self.max_checkpoints:]

    def load_checkpoint(self, model: nn.Module, optimizer: Optional[torch.optim.Optimizer] = None,
                        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
                        checkpoint_path: Optional[str] = None,
                        load_best: bool = False) -> Dict[str, Any]:
        """加载检查点"""
        if checkpoint_path is None:
            if load_best:
                checkpoint_path = os.path.join(self.checkpoint_dir, 'best_model.pth')
            else:
                checkpoint_path = os.path.join(self.checkpoint_dir, 'latest_model.pth')

        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location='cpu')

        model.load_state_dict(checkpoint['model_state_dict'])

        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if scheduler is not None and 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        logger.info(f"Loaded checkpoint from: {checkpoint_path}")
        logger.info(f"Epoch: {checkpoint.get('epoch', 'N/A')}")
        logger.info(f"Metrics: {checkpoint.get('metrics', {})}")

        return checkpoint

    def get_best_model_info(self) -> Dict[str, Any]:
        """获取最佳模型信息"""
        return {
            'best_metric': self.best_metric,
            'best_epoch': self.best_epoch,
            'monitor_metric': self.monitor_metric,
            'best_model_path': os.path.join(self.checkpoint_dir, 'best_model.pth')
        }


def save_checkpoint(model: nn.Module, optimizer: torch.optim.Optimizer,
                    epoch: int, loss: float, accuracy: float,
                    save_path: str, **kwargs) -> None:
    """简单的检查点保存函数"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'accuracy': accuracy,
        'timestamp': datetime.now().isoformat(),
        **kwargs
    }

    torch.save(checkpoint, save_path)
    logger.info(f"Checkpoint saved to {save_path}")


def load_checkpoint(model: nn.Module, optimizer: Optional[torch.optim.Optimizer],
                    checkpoint_path: str, device: torch.device) -> Dict[str, Any]:
    """简单的检查点加载函数"""
    checkpoint = torch.load(checkpoint_path, map_location=device)

    model.load_state_dict(checkpoint['model_state_dict'])

    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    logger.info(f"Checkpoint loaded from {checkpoint_path}")
    logger.info(f"Epoch: {checkpoint.get('epoch', 'N/A')}")
    logger.info(f"Loss: {checkpoint.get('loss', 'N/A')}")
    logger.info(f"Accuracy: {checkpoint.get('accuracy', 'N/A')}")

    return checkpoint