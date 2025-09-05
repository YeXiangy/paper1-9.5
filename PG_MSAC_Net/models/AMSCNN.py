"""
AMSCNN: Adaptive Multi-Scale CNN (Simplified Version)
自适应多尺度卷积神经网络 (简化版)
"""

import torch
import torch.nn as nn

class MultiScaleConvBlock(nn.Module):
    """多尺度卷积块 (保持不变)"""
    def __init__(self, in_channels, out_channels, kernel_sizes=[3, 7, 15]):
        super(MultiScaleConvBlock, self).__init__()
        self.conv_branches = nn.ModuleList()
        for kernel_size in kernel_sizes:
            branch = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size,
                          padding=kernel_size // 2, bias=False),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(2, stride=2)
            )
            self.conv_branches.append(branch)

    def forward(self, x):
        multi_scale_features = [branch(x) for branch in self.conv_branches]
        return multi_scale_features

class PhysicalModulator(nn.Module):
    """简化的物理特征调制器"""
    def __init__(self, physical_dim, feature_dim):
        super(PhysicalModulator, self).__init__()
        self.modulation_network = nn.Sequential(
            nn.Linear(physical_dim, feature_dim * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(feature_dim * 2, feature_dim),
            nn.Sigmoid()
        )

    def forward(self, physical_code):
        return self.modulation_network(physical_code)

class AdaptiveMultiScaleCNN(nn.Module):
    """简化的自适应多尺度CNN"""
    def __init__(self, config, physical_dim=128):
        super(AdaptiveMultiScaleCNN, self).__init__()
        self.config = config
        self.physical_dim = physical_dim

        self.multi_scale_conv = MultiScaleConvBlock(
            in_channels=1,
            out_channels=config.scale_channels,
            kernel_sizes=config.kernel_sizes
        )
        
        # 计算多尺度特征的总通道数
        self.multi_scale_channels = len(config.kernel_sizes) * config.scale_channels
        
        self.physical_modulator = PhysicalModulator(
            physical_dim=physical_dim,
            feature_dim=self.multi_scale_channels  # 使用实际的多尺度通道数
        )
        
        # feature_fusion层使用实际的多尺度通道数作为输入
        self.feature_fusion = nn.Sequential(
            nn.Conv1d(self.multi_scale_channels, config.conv_channels[0],
                      kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(config.conv_channels[0]),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2, stride=2)
        )
        self.conv_layers = nn.ModuleList()
        in_channels = config.conv_channels[0]
        for out_channels in config.conv_channels[1:]:
            conv_block = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(2, stride=2),
                nn.Dropout1d(config.dropout_rate)
            )
            self.conv_layers.append(conv_block)
            in_channels = out_channels
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.flatten = nn.Flatten()
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, signal, physical_code):
        # 多尺度卷积特征提取
        multi_scale_features = self.multi_scale_conv(signal)
        concatenated_features = torch.cat(multi_scale_features, dim=1)
        
        # 物理特征调制
        modulation_weights = self.physical_modulator(physical_code)
        modulated_features = concatenated_features * modulation_weights.unsqueeze(-1)
        
        # 特征融合和后续处理
        fused_features = self.feature_fusion(modulated_features)
        deep_features = fused_features
        for conv_layer in self.conv_layers:
            deep_features = conv_layer(deep_features)
        global_features = self.global_pool(deep_features)
        output_features = self.flatten(global_features)
        return output_features

    def get_attention_weights(self, signal, physical_code):
        with torch.no_grad():
            modulation_weights = self.physical_modulator(physical_code)
            return {'modulation_weights': modulation_weights.cpu().numpy()}