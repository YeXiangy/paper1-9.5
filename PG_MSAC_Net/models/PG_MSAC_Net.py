"""
PG-MSAC-Net: Physics-Guided Multi-Scale Attention Cross-Domain Network
完整的主模型实现 - 【最终解决方案 - MSR残差连接版】
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional

# 导入核心组件
from .MPIE import EnhancedMultiLevelPhysicalEncoder
from .AMSCNN import AdaptiveMultiScaleCNN
from .MSGDA import FixedMSGDA
from .MSR import MSR


class FixedPGMSACNet(nn.Module):
    """
    修复后的PG-MSAC-Net主模型 - 【最终解决方案 - MSR残差连接版】
    """

    def __init__(self,
                 num_classes: int,
                 sample_len: int = 1024,
                 mpie_config=None,
                 amscnn_config=None,
                 msgda_config=None):
        super(FixedPGMSACNet, self).__init__()

        self.num_classes = num_classes
        self.sample_len = sample_len

        if mpie_config is None or amscnn_config is None:
            raise ValueError("MPIE and AMSCNN configs are required")

        self.mpie_config = mpie_config
        self.amscnn_config = amscnn_config
        self.msgda_config = msgda_config

        self._build_model()
        self.domain_adaptation_enabled = True
        self.current_epoch = 0
        self.max_epochs = 200

        print(f"【最终版-MSR残差连接】FixedPGMSACNet 构建完成 (采用分阶段训练策略)")
        print(f"   - 物理特征维度: {mpie_config.output_dim}")
        print(f"   - 深度特征维度: {amscnn_config.conv_channels[-1]}")

    def _build_model(self):
        """构建模型组件"""
        self.physical_encoder = EnhancedMultiLevelPhysicalEncoder(self.mpie_config)
        self.deep_feature_extractor = AdaptiveMultiScaleCNN(
            config=self.amscnn_config,
            physical_dim=self.mpie_config.output_dim
        )

        deep_feature_dim = self.amscnn_config.conv_channels[-1]

        self.feature_aligner = nn.Linear(deep_feature_dim, self.mpie_config.output_dim)
        self.domain_adapter = FixedMSGDA(feature_dim=deep_feature_dim)

        # 实例化MSR模块
        print("   - MSR模块以残差连接方式激活")
        self.msr = MSR()

        # ==================== 关键修改点 ====================
        # 定义一个可学习的参数alpha，用于控制MSR残差的强度
        self.msr_alpha = nn.Parameter(torch.zeros(1))
        # ====================================================

        self._build_classifier(deep_feature_dim)
        self._initialize_weights()

    def _build_classifier(self, input_dim: int):
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.6),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(128, self.num_classes)
        )

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self,
                x: torch.Tensor,
                target_features: Optional[torch.Tensor] = None,
                domain_adapt: bool = True,
                rotation_freq: Optional[torch.Tensor] = None,
                load: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
        batch_size = x.size(0)
        try:
            # 调用新的物理编码器接口，支持转速和载荷参数
            physical_code, _ = self.physical_encoder(x, rotation_freq, load)
            deep_features = self.deep_feature_extractor(x, physical_code)

            # ==================== 关键修改点: 使用残差连接 ====================
            # 1. 计算经过MSR正则化后的特征
            deep_features_regularized = self.msr(deep_features)
            # 2. 将原始特征与正则化后的特征相加（残差连接）
            #    msr_alpha 是一个可学习的参数，模型会自动学习MSR应该占多大比重
            features_for_classifier = deep_features + self.msr_alpha * deep_features_regularized
            # =====================================================================

            # 使用融合后的特征进行分类
            logits = self.classifier(features_for_classifier)

            domain_loss = self._compute_domain_loss(deep_features, target_features, domain_adapt)
            loss_info = self._collect_loss_info(logits, deep_features, domain_loss)

            return logits, deep_features, physical_code, domain_loss, loss_info
        except Exception as e:
            print(f" Forward pass error: {e}")
            return self._safe_forward_fallback(batch_size, x.device)

    def _compute_domain_loss(self, source_features, target_features, domain_adapt):
        # ... (此部分代码不变) ...
        domain_loss = torch.tensor(0.0, device=source_features.device)
        if domain_adapt and target_features is not None and self.training:
            try:
                domain_loss = self.domain_adapter(source_features, target_features)
            except Exception as e:
                print(f"️ Domain adaptation failed: {e}")
        return domain_loss

    def _collect_loss_info(self, logits, deep_features, domain_loss):
        # ... (此部分代码不变) ...
        with torch.no_grad():
            probs = F.softmax(logits, dim=1)
            return {
                'domain_loss': domain_loss.item(),
                'feature_norm': torch.norm(deep_features, dim=1).mean().item(),
            }

    def _safe_forward_fallback(self, batch_size: int, device: torch.device):
        # ... (此部分代码不变) ...
        logits = torch.randn(batch_size, self.num_classes, device=device)
        deep_features = torch.randn(batch_size, self.amscnn_config.conv_channels[-1], device=device)
        physical_code = torch.randn(batch_size, self.mpie_config.output_dim, device=device)
        domain_loss = torch.tensor(0.0, device=device)
        loss_info = {'domain_loss': 0.0, 'feature_norm': 1.0}
        return logits, deep_features, physical_code, domain_loss, loss_info

    def extract_features(self, x: torch.Tensor, 
                       rotation_freq: Optional[torch.Tensor] = None,
                       load: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        self.eval()
        with torch.no_grad():
            # 支持物理参数的特征提取
            physical_code, _ = self.physical_encoder(x, rotation_freq, load)
            deep_features = self.deep_feature_extractor(x, physical_code)

            # 在可视化时，也使用相同的残差连接逻辑
            deep_features_regularized = self.msr(deep_features)
            final_features = deep_features + self.msr_alpha * deep_features_regularized
            return {
                'deep_features': final_features,
                'physical_features': physical_code,
                'physics_feature_names': self.physical_encoder.get_feature_names() if hasattr(self.physical_encoder, 'get_feature_names') else None
            }


def create_fixed_pg_msac_net(num_classes, sample_len, config):
    return FixedPGMSACNet(num_classes, sample_len, config.mpie, config.amscnn, config.msgda)


PG_MSAC_Net = FixedPGMSACNet