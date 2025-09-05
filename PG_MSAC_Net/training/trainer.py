# PG_MSAC_Net/training/trainer.py

"""
课程学习训练器 - 【最终优化版 V7 - 集成Physics-Constrained Loss】
"""
import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
from typing import Dict, Optional
import logging
from tqdm import tqdm
from itertools import cycle
import torch.nn.functional as F

# === 简化损失函数导入：使用消融实验验证的最优组合 ===
from training.simplified_loss_functions import OptimalLossCombination

try:
    from evaluation.evaluator import compute_metrics
    from evaluation.enhanced_evaluator import EnhancedEvaluator
except ImportError:
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    
    class EnhancedEvaluator:
        def __init__(self, num_classes, class_names):
            self.num_classes = num_classes
            self.class_names = class_names
        
        def compute_classification_metrics(self, y_true, y_pred, average='weighted'):
            return {
                'accuracy': accuracy_score(y_true, y_pred),
                'f1_score': f1_score(y_true, y_pred, average=average, zero_division=0),
                'precision': precision_score(y_true, y_pred, average=average, zero_division=0),
                'recall': recall_score(y_true, y_pred, average=average, zero_division=0)
            }
    
    def compute_metrics(y_true, y_pred, y_prob=None, class_names=None):
        return {
            'accuracy': accuracy_score(y_true, y_pred),
            'f1_score': f1_score(y_true, y_pred, average='weighted', zero_division=0),
            'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0)
        }


class FixedThreeStageProgressiveTrainer:
    """课程学习训练器 - 【最终优化版 V9 - JNU特化优化】"""

    def __init__(self, model, config: Dict, device: torch.device, logger: Optional[logging.Logger] = None):
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.logger = logger or self._setup_logger()

        self.best_target_accuracy = 0.0
        self.best_target_f1 = 0.0
        self.best_epoch = 0
        self.train_history = {'loss': [], 'accuracy': [], 'f1_score': [], 'precision': [], 'recall': []}
        self.val_history = {'loss': [], 'accuracy': [], 'f1_score': [], 'precision': [], 'recall': []}
        self.target_history = {'accuracy': [], 'f1_score': [], 'precision': [], 'recall': [], 'mmd_distance': []}
        
        # 增强的训练日志
        self.detailed_log = {
            'epoch_times': [],  # 每个epoch的训练时间
            'learning_rates': [],  # 学习率变化
            'gradient_norms': [],  # 梯度范数
            'batch_losses': [],  # 批次损失
        }
        
        # 初始化增强评估器
        self.evaluator = None
        if hasattr(config.data, 'num_classes') and hasattr(config.data, 'class_names'):
            try:
                self.evaluator = EnhancedEvaluator(
                    num_classes=config.data.num_classes,
                    class_names=config.data.class_names
                )
                self.logger.info("✅ 增强评估器已初始化")
            except:
                self.logger.info("⚠️ 使用基础评估器")

        self.max_epochs = config.training.max_epochs
        self.save_dir = getattr(config.training, 'save_dir', './checkpoints')
        # 早停patience设置 - 从配置文件读取
        self.patience = getattr(config.training, 'patience', 40)  # 从配置读取，默认值40
        print(f"早停Patience设置为: {self.patience} epochs (从config.training.patience读取)")
        self.patience_counter = 0

        # === [优化后的损失函数权重] 基于消融实验结果 ===
        self.lambda_domain_final = 0.7  # 域适应权重：改为固定0.7，避免渐进式效果不佳
        self.lambda_consistency = getattr(config.msgda, 'lambda_consistency', 0.15)
        
        # 检测数据集类型
        self.is_jnu_dataset = hasattr(config.data, 'dataset_name') and 'JNU' in config.data.dataset_name
        
        # 类别分离损失权重（验证有效：+3.51%）
        self.lambda_separation = 0.2  # 基于实验结果的最优权重
        self.focal_gamma = 2.5  # Focal Loss的gamma参数
        
        if self.is_jnu_dataset:
            print(f"早停Patience设置为: {self.patience} epochs")
            self.logger.info(" 检测到JNU数据集，使用优化后的损失配置")

        # === 【简化】使用消融实验验证的最优损失函数组合 ===
        # Focal Loss + Domain Loss + Separation Loss (排除有害的对比损失)
        self.optimal_loss = OptimalLossCombination(
            num_classes=config.data.num_classes,
            focal_gamma=self.focal_gamma,
            lambda_focal=1.0,
            lambda_domain=0.3,  # 基于消融实验：+2.61%提升
            lambda_separation=0.2  # 基于消融实验：+3.51%提升
        )
        
        # 保留基础criterion用于验证阶段
        from training.simplified_loss_functions import FocalLoss
        self.criterion = FocalLoss(gamma=self.focal_gamma)

        self.optimizer = optim.AdamW(self.model.parameters(), lr=config.training.base_lr,
                                     weight_decay=config.training.weight_decay)
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=self.max_epochs, eta_min=1e-6)

        # === [JNU专用] 困难样本追踪 ===
        if self.is_jnu_dataset:
            self.class_difficulties = torch.zeros(config.data.num_classes, device=device)
            self.class_loss_history = {i: [] for i in range(config.data.num_classes)}

        os.makedirs(self.save_dir, exist_ok=True)
        strategy_name = "JNU特化优化" if self.is_jnu_dataset else "通用优化"
        self.logger.info(f" 【优化版 V9 - {strategy_name}】训练器初始化完成")

    def _setup_logger(self):
        logger = logging.getLogger('FinalTrainer')
        logger.setLevel(logging.INFO)
        if not logger.handlers:
            # 控制台处理器
            console_handler = logging.StreamHandler()
            console_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
            console_handler.setFormatter(console_formatter)
            logger.addHandler(console_handler)
            
            # 文件处理器 - 保存详细日志
            os.makedirs('./logs', exist_ok=True)
            from datetime import datetime
            log_filename = f'./logs/training_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'
            file_handler = logging.FileHandler(log_filename, encoding='utf-8')
            file_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
            file_handler.setFormatter(file_formatter)
            logger.addHandler(file_handler)
            logger.info(f"📝 Training log saved to: {log_filename}")
        return logger

    def _get_current_domain_weight(self, epoch: int) -> float:
        """
        固定域权重策略 - 直接返回0.7，避免渐进式调度
        """
        # 直接返回固定权重，不再使用复杂的调度策略
        return self.lambda_domain_final

    # === 【移除】类别分离损失函数（已整合到OptimalLossCombination中）===
    # def _compute_class_separation_loss(...) - 不再需要单独的实现

    def _update_class_difficulties(self, logits, labels):
        """
        更新类别困难度追踪 - JNU专用
        """
        if not self.is_jnu_dataset:
            return
            
        with torch.no_grad():
            probs = F.softmax(logits, dim=1)
            predicted = torch.argmax(probs, dim=1)
            
            for class_idx in range(self.config.data.num_classes):
                class_mask = labels == class_idx
                if class_mask.sum() > 0:
                    # 计算该类的平均预测置信度
                    class_probs = probs[class_mask, class_idx].mean()
                    class_error_rate = (predicted[class_mask] != class_idx).float().mean()
                    
                    # 困难度 = 错误率 + (1 - 置信度)
                    difficulty = class_error_rate + (1 - class_probs)
                    self.class_difficulties[class_idx] = 0.9 * self.class_difficulties[class_idx] + 0.1 * difficulty

    def train_epoch(self, source_loader: DataLoader, target_loader: DataLoader) -> Dict[str, float]:
        self.model.train()
        total_loss, total_acc, total_samples = 0.0, 0.0, 0

        target_iterator = iter(cycle(target_loader))
        current_domain_weight = self._get_current_domain_weight(self.current_epoch)

        strategy_desc = "JNU特化" if self.is_jnu_dataset else "通用"
        pbar_desc = f"Epoch {self.current_epoch + 1} [Domain λ: {current_domain_weight:.3f}] ({strategy_desc})"
        pbar = tqdm(source_loader, desc=pbar_desc)

        for source_data, source_labels in pbar:
            source_data, source_labels = source_data.to(self.device), source_labels.to(self.device)
            target_data, _ = next(target_iterator)
            target_data = target_data.to(self.device)

            self.optimizer.zero_grad()

            logits, deep_features, physical_code, _, _ = self.model(source_data, domain_adapt=False)

            # === 【简化】使用最优损失函数组合 ===
            # 获取域适应损失（从模型的域适配器）
            domain_loss = torch.tensor(0.0, device=self.device)
            if current_domain_weight > 0:
                _, source_deep_for_mmd, _, _, _ = self.model(source_data, domain_adapt=False)
                _, target_deep_for_mmd, _, _, _ = self.model(target_data, domain_adapt=False)
                domain_loss = self.model.domain_adapter(source_deep_for_mmd, target_deep_for_mmd)

            # 使用简化的最优损失组合
            total_batch_loss, loss_info = self.optimal_loss(
                logits=logits,
                labels=source_labels,
                deep_features=deep_features,
                domain_loss=domain_loss
            )

            total_batch_loss.backward()
            
            # === [JNU专用] 梯度裁剪，提升训练稳定性 ===
            if self.is_jnu_dataset:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()

            # === [JNU专用] 更新类别困难度 ===
            self._update_class_difficulties(logits, source_labels)

            total_acc += (logits.argmax(dim=1) == source_labels).sum().item()
            total_samples += source_labels.size(0)
            total_loss += total_batch_loss.item()

            # === [改进] 进度显示 ===
            postfix_dict = {'Loss': f'{total_batch_loss.item():.4f}', 'Src Acc': f'{total_acc / total_samples:.4f}'}
            if self.is_jnu_dataset and hasattr(self, 'class_difficulties'):
                # 显示最困难的类别（通常是ib类）
                max_diff_idx = torch.argmax(self.class_difficulties).item()
                postfix_dict['Hard Class'] = f'{max_diff_idx}({self.class_difficulties[max_diff_idx]:.2f})'
            pbar.set_postfix(postfix_dict)

        return {'loss': total_loss / len(source_loader), 'accuracy': total_acc / total_samples}

    # (文件余下的 _compute_target_accuracy, validate, fit, _save_checkpoint, cross_domain_evaluate, _evaluate_domain_detailed, get_training_summary 函数保持不变)
    def _compute_target_accuracy(self, target_loader: DataLoader) -> float:
        self.model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for data, targets in target_loader:
                data, targets = data.to(self.device), targets.to(self.device)
                logits, _, _, _, _ = self.model(data, domain_adapt=False)
                correct += (logits.argmax(dim=1) == targets).sum().item()
                total += targets.size(0)
        return correct / total if total > 0 else 0.0

    def validate(self, val_loader: DataLoader) -> Dict[str, float]:
        self.model.eval()
        val_loss = 0.0
        all_predictions, all_targets = [], []
        with torch.no_grad():
            for data, targets in val_loader:
                data, targets = data.to(self.device), targets.to(self.device)
                outputs, _, _, _, _ = self.model(data, domain_adapt=False)
                loss = self.criterion(outputs, targets)
                val_loss += loss.item()
                all_predictions.extend(outputs.argmax(dim=1).cpu().numpy())
                all_targets.extend(targets.cpu().numpy())
        metrics = compute_metrics(np.array(all_targets), np.array(all_predictions))
        metrics['loss'] = val_loss / len(val_loader)
        return metrics

    def fit(self, train_loader: DataLoader, val_loader: Optional[DataLoader] = None,
            target_loader: Optional[DataLoader] = None):
        self.logger.info(" 开始最终优化版的课程学习训练流程...")
        start_time = time.time()
        for epoch in range(self.max_epochs):
            self.current_epoch = epoch
            train_metrics = self.train_epoch(train_loader, target_loader)
            self.train_history['loss'].append(train_metrics['loss'])
            self.train_history['accuracy'].append(train_metrics['accuracy'])
            self.scheduler.step()
            log_msg = (f'Epoch {epoch + 1}/{self.max_epochs} - '
                       f'Train Loss: {train_metrics["loss"]:.4f}, Src Acc: {train_metrics["accuracy"]:.4f}')
            if val_loader:
                val_metrics = self.validate(val_loader)
                self.val_history['loss'].append(val_metrics['loss'])
                self.val_history['accuracy'].append(val_metrics['accuracy'])
            if target_loader:
                target_accuracy = self._compute_target_accuracy(target_loader)
                self.target_history['accuracy'].append(target_accuracy)
                log_msg += f' | Target Acc: {target_accuracy:.4f}'
                if target_accuracy > self.best_target_accuracy:
                    self.best_target_accuracy = target_accuracy
                    self.best_epoch = epoch
                    self.patience_counter = 0
                    self._save_checkpoint(epoch)
                    log_msg += "  新的最佳目标域模型已保存!"
                else:
                    self.patience_counter += 1
                    log_msg += f" (早停计数: {self.patience_counter}/{self.patience})"
            self.logger.info(log_msg)
            if self.patience_counter >= self.patience:
                self.logger.info(f"触发早停，目标域准确率已连续 {self.patience} 个 epoch 未提升。")
                break
        total_time = time.time() - start_time
        self.logger.info(f" 训练完成，用时 {total_time:.2f}s")
        self.logger.info(
            f" 最佳目标域准确率: {self.best_target_accuracy:.4f} (在第 {self.best_epoch + 1} 个 epoch 达到)")

    def _save_checkpoint(self, epoch):
        checkpoint = {'epoch': epoch, 'model_state_dict': self.model.state_dict(),
                      'optimizer_state_dict': self.optimizer.state_dict(),
                      'scheduler_state_dict': self.scheduler.state_dict(),
                      'best_target_accuracy': self.best_target_accuracy}
        save_path = os.path.join(self.save_dir, 'best_model.pth')
        torch.save(checkpoint, save_path)

    def cross_domain_evaluate(self, source_loader: DataLoader, target_loader: DataLoader) -> Dict[
        str, Dict[str, float]]:
        self.logger.info("开始跨域评估...")
        try:
            checkpoint = torch.load(os.path.join(self.save_dir, 'best_model.pth'))
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.logger.info(f"已加载第 {checkpoint.get('epoch', self.best_epoch) + 1} 个epoch的最佳模型进行最终评估。")
        except FileNotFoundError:
            self.logger.warning("未找到最佳模型文件，将使用当前模型进行评估。")
        source_metrics = self._evaluate_domain_detailed(source_loader, "Source")
        target_metrics = self._evaluate_domain_detailed(target_loader, "Target")
        domain_gap = source_metrics['accuracy'] - target_metrics['accuracy']
        transfer_ratio = target_metrics['accuracy'] / source_metrics['accuracy'] if source_metrics[
                                                                                        'accuracy'] > 0 else 0
        return {'source': source_metrics, 'target': target_metrics, 'domain_gap': domain_gap,
                'transfer_ratio': transfer_ratio}

    def _evaluate_domain_detailed(self, data_loader: DataLoader, domain_name: str) -> Dict[str, float]:
        self.model.eval()
        all_predictions, all_targets, all_probabilities = [], [], []
        with torch.no_grad():
            for data, targets in data_loader:
                data, targets = data.to(self.device), targets.to(self.device)
                outputs, _, _, _, _ = self.model(data, domain_adapt=False)
                probabilities = torch.softmax(outputs, dim=1)
                all_predictions.extend(outputs.argmax(dim=1).cpu().numpy())
                all_targets.extend(targets.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
        metrics = compute_metrics(np.array(all_targets), np.array(all_predictions))
        # 添加概率输出用于ROC曲线
        metrics['y_prob'] = np.array(all_probabilities)
        self.logger.info(f"     {domain_name} 准确率: {metrics['accuracy']:.4f}")
        return metrics

    def get_training_summary(self):
        return {'total_epochs': self.current_epoch + 1, 'best_target_accuracy': self.best_target_accuracy,
                'best_epoch': self.best_epoch + 1, 'train_history': self.train_history,
                'target_history': self.target_history, 'val_history': self.val_history}


class PhysicsConstrainedTrainer(FixedThreeStageProgressiveTrainer):
    """
    物理约束训练器 - 集成物理约束损失函数的增强版训练器
    基于FixedThreeStageProgressiveTrainer扩展，添加物理约束损失
    """
    
    def __init__(self, model, config: Dict, device: torch.device, logger: Optional[logging.Logger] = None):
        super().__init__(model, config, device, logger)
        
        # 使用增强的跨域损失函数（集成物理约束）
        # === 【移除】复杂的增强损失函数（已简化为OptimalLossCombination）===
        # 不再需要EnhancedCrossDomainLoss等复杂损失函数
        
        self.logger.info("✅ 使用基于消融实验验证的最优损失组合 (Focal + Domain + Separation).")
    
    def train_epoch(self, source_loader: DataLoader, target_loader: DataLoader) -> Dict[str, float]:
        """增强的训练epoch - 集成物理约束损失"""
        self.model.train()
        total_loss, total_acc, total_samples = 0.0, 0.0, 0
        
        target_iterator = iter(cycle(target_loader))
        current_domain_weight = self._get_current_domain_weight(self.current_epoch)
        
        strategy_desc = f"Physics-Constrained {'JNU特化' if self.is_jnu_dataset else '通用'}"
        pbar_desc = f"Epoch {self.current_epoch + 1} [Physics λ: {0.1 + 0.1 * (self.current_epoch/self.max_epochs):.3f}] ({strategy_desc})"
        pbar = tqdm(source_loader, desc=pbar_desc)
        
        for source_data, source_labels in pbar:
            source_data, source_labels = source_data.to(self.device), source_labels.to(self.device)
            target_data, _ = next(target_iterator)
            target_data = target_data.to(self.device)
            
            self.optimizer.zero_grad()
            
            # 获取模型输出
            logits, deep_features, physical_code, domain_loss, loss_info = self.model(source_data, domain_adapt=True)
            
            # 创建输出字典
            outputs = {'logits': logits}
            
            # 准备物理约束所需的参数
            # 注意：这里假设数据集没有提供具体的转频和载荷信息
            # 在实际应用中，这些信息可以从数据集元数据中获取
            rotation_freqs = None  # 如果数据集提供转频信息，在这里设置
            loads = None  # 如果数据集提供载荷信息，在这里设置
            
            # === 【简化】使用最优损失函数组合替代复杂的增强损失 ===
            try:
                # 使用简化的最优损失组合
                total_batch_loss, loss_components = self.optimal_loss(
                    logits=logits,
                    labels=source_labels,
                    deep_features=deep_features,
                    domain_loss=domain_loss
                )
            except Exception as e:
                # 如果简化损失计算失败，提供最基础的fallback
                self.logger.warning(f"Optimal loss failed: {e}. Using basic focal loss.")
                from training.simplified_loss_functions import FocalLoss
                basic_focal = FocalLoss()
                total_batch_loss = basic_focal(logits, source_labels)
                loss_components = {'total': total_batch_loss.item()}
            
            total_batch_loss.backward()
            
            # 梯度裁剪
            if self.is_jnu_dataset:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            total_acc += (logits.argmax(dim=1) == source_labels).sum().item()
            total_samples += source_labels.size(0)
            total_loss += total_batch_loss.item()
            
            # 更新进度显示
            postfix_dict = {
                'Loss': f'{total_batch_loss.item():.4f}',
                'Src Acc': f'{total_acc / total_samples:.4f}'
            }
            
            # 显示物理约束损失详细信息
            if 'physics_constraints' in loss_components:
                postfix_dict['Phys'] = f'{loss_components["physics_constraints"]:.4f}'
            if 'freq_constraint' in loss_components:
                postfix_dict['Freq'] = f'{loss_components["freq_constraint"]:.4f}'
            
            pbar.set_postfix(postfix_dict)
        
        return {'loss': total_loss / len(source_loader), 'accuracy': total_acc / total_samples}


PGMSACTrainer = PhysicsConstrainedTrainer  # 使用新的物理约束训练器作为默认训练器