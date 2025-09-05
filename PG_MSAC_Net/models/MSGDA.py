"""
Fixed MSGDA: Multi-Statistical Guided Domain Adapter - 修复版本
参考论文中的KMMD和动态权重方法
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional


class KurtosisMMD(nn.Module):
    """基于峭度的MMD计算器 - 参考论文1的KMMD方法"""

    def __init__(self, base_sigma: float = 1.0):
        super().__init__()
        self.base_sigma = base_sigma
        self.epsilon = 1e-8

    def compute_kurtosis(self, x):
        """计算特征的峭度值"""
        # x: [batch_size, feature_dim]
        if x.dim() != 2:
            x = x.view(x.size(0), -1)

        mean = torch.mean(x, dim=0, keepdim=True)
        std = torch.std(x, dim=0, keepdim=True) + self.epsilon
        normalized = (x - mean) / std

        # 计算四阶中心矩（峭度）
        kurtosis = torch.mean(normalized ** 4, dim=0) - 3.0
        return torch.mean(torch.abs(kurtosis))  # 返回平均绝对峭度

    def gaussian_kernel(self, x, y, sigma):
        """高斯核函数"""
        # x: [batch_size, feature_dim], y: [batch_size, feature_dim]
        if x.dim() != 2:
            x = x.view(x.size(0), -1)
        if y.dim() != 2:
            y = y.view(y.size(0), -1)

        # 计算欧几里得距离
        dist = torch.cdist(x, y, p=2) ** 2
        gamma = 1.0 / (2.0 * sigma ** 2 + self.epsilon)
        return torch.exp(-gamma * dist)

    def forward(self, source_features, target_features):
        """计算基于峭度的MMD损失"""
        # 确保特征维度一致
        if source_features.dim() != 2:
            source_features = source_features.view(source_features.size(0), -1)
        if target_features.dim() != 2:
            target_features = target_features.view(target_features.size(0), -1)

        # 计算峭度差异
        source_kurtosis = self.compute_kurtosis(source_features)
        target_kurtosis = self.compute_kurtosis(target_features)
        kurtosis_diff = torch.abs(source_kurtosis - target_kurtosis)

        # 基于峭度差异调整sigma
        adaptive_sigma = self.base_sigma * (1 + 0.5 * kurtosis_diff)

        # 确保batch size一致
        batch_size = min(source_features.size(0), target_features.size(0))
        source_features = source_features[:batch_size]
        target_features = target_features[:batch_size]

        # 计算MMD
        K_ss = self.gaussian_kernel(source_features, source_features, adaptive_sigma)
        K_tt = self.gaussian_kernel(target_features, target_features, adaptive_sigma)
        K_st = self.gaussian_kernel(source_features, target_features, adaptive_sigma)

        mmd_loss = K_ss.mean() + K_tt.mean() - 2 * K_st.mean()

        # 确保损失为正
        return torch.clamp(mmd_loss, min=0.001)


class DynamicKLWeight(nn.Module):
    """动态KL散度权重计算器 - 参考论文3的DKLDW方法"""

    def __init__(self):
        super().__init__()
        self.epsilon = 1e-8

    def compute_kl_divergence(self, source_features, target_features):
        """计算KL散度"""
        # 将特征转换为概率分布
        source_prob = F.softmax(source_features, dim=1)
        target_prob = F.softmax(target_features, dim=1)

        # 计算KL散度
        kl_div = F.kl_div(
            torch.log(source_prob + self.epsilon),
            target_prob,
            reduction='batchmean'
        )

        return torch.clamp(kl_div, min=0.0, max=10.0)  # 限制范围

    def forward(self, source_features, target_features):
        """计算动态权重因子"""
        kl_div = self.compute_kl_divergence(source_features, target_features)

        # 将KL散度转换为权重因子 μ ∈ [0.1, 0.9]
        mu = torch.sigmoid(kl_div) * 0.8 + 0.1

        return mu.item()


class GentleDomainDiscriminator(nn.Module):
    """温和域判别器 - 避免过度对抗"""

    def __init__(self, feature_dim: int):
        super().__init__()

        self.discriminator = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, features):
        if features.dim() != 2:
            features = features.view(features.size(0), -1)
        return self.discriminator(features)


class FixedMSGDA(nn.Module):
    """修复后的多统计量引导域适应器"""

    def __init__(self, feature_dim: int = 512, **kwargs):
        super().__init__()
        self.feature_dim = feature_dim

        # 核心组件
        self.kurtosis_mmd = KurtosisMMD(base_sigma=1.0)
        self.dynamic_kl_weight = DynamicKLWeight()
        self.domain_discriminator = GentleDomainDiscriminator(feature_dim)

        # 对抗损失权重
        self.adversarial_weight = 0.3

    def compute_adversarial_loss(self, source_features, target_features):
        """计算对抗损失"""
        try:
            batch_size = min(source_features.size(0), target_features.size(0))
            source_features = source_features[:batch_size]
            target_features = target_features[:batch_size]

            # 域标签
            source_labels = torch.zeros(batch_size, 1, device=source_features.device)
            target_labels = torch.ones(batch_size, 1, device=target_features.device)

            # 判别器预测
            source_pred = self.domain_discriminator(source_features.detach())
            target_pred = self.domain_discriminator(target_features.detach())

            # 判别器损失
            d_loss_source = F.binary_cross_entropy(source_pred, source_labels)
            d_loss_target = F.binary_cross_entropy(target_pred, target_labels)
            d_loss = (d_loss_source + d_loss_target) * 0.5

            # 生成器损失（特征提取器的对抗损失）
            confused_source = self.domain_discriminator(source_features)
            confused_target = self.domain_discriminator(target_features)

            g_loss = (
                             F.binary_cross_entropy(confused_source, target_labels) +
                             F.binary_cross_entropy(confused_target, source_labels)
                     ) * 0.5

            return g_loss * self.adversarial_weight

        except Exception as e:
            print(f"Adversarial loss computation failed: {e}")
            return torch.tensor(0.0, device=source_features.device, requires_grad=True)

    def forward(self,
                source_features: torch.Tensor,
                target_features: torch.Tensor,
                epoch: int = 0,
                max_epochs: int = 200,
                **kwargs) -> torch.Tensor:
        """
        前向传播 - 修复版
        简化损失函数，仅使用更稳定的KMMD损失，移除不稳定的对抗损失和动态KL权重
        """
        try:
            # 确保特征维度匹配
            if source_features.dim() != 2:
                source_features = source_features.view(source_features.size(0), -1)
            if target_features.dim() != 2:
                target_features = target_features.view(target_features.size(0), -1)

            # 特征维度对齐
            min_dim = min(source_features.size(1), target_features.size(1))
            source_features = source_features[:, :min_dim]
            target_features = target_features[:, :min_dim]

            # 1. 仅计算基于峭度的MMD损失 (KMMD)
            kmmd_loss = self.kurtosis_mmd(source_features, target_features)

            # 2. 确保损失值有效
            if torch.isnan(kmmd_loss) or torch.isinf(kmmd_loss):
                print(f"️ KMMD domain loss is NaN/Inf, using fallback value.")
                domain_loss = torch.tensor(0.1, device=source_features.device, requires_grad=True)
            else:
                domain_loss = torch.clamp(kmmd_loss, min=0.001, max=10.0)

            return domain_loss

        except Exception as e:
            print(f" Domain adaptation forward pass failed: {e}")
            return torch.tensor(0.1, device=source_features.device, requires_grad=True)

    def get_alignment_info(self, epoch, max_epochs):
        """获取对齐信息"""
        return {
            'alignment_strength': min(1.0, epoch / max_epochs),
            'training_stage': 'Active Alignment',
            'method': 'KMMD + Dynamic KL Weight',
            'adversarial_weight': self.adversarial_weight
        }


# 保持向后兼容
ProgressiveMultiStatGuidedDomainAdapter = FixedMSGDA
EnhancedMSGDA = FixedMSGDA

__all__ = [
    'FixedMSGDA',
    'KurtosisMMD',
    'DynamicKLWeight',
    'GentleDomainDiscriminator',
    # 向后兼容
    'ProgressiveMultiStatGuidedDomainAdapter',
    'EnhancedMSGDA'
]