"""
PhysicsInvariantExtractor: 物理不变特征提取器 - 基于DPICEN思想
提取15-20维真正的物理不变特征，解决转速载荷敏感性问题
替代原有的MPIE模块，实现跨工况物理不变性
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple, Dict


class BearingGeometry:
    """轴承几何参数类 - 用于计算理论故障频率"""
    
    def __init__(self, ball_diameter=7.94, pitch_diameter=39.04, 
                 num_balls=9, contact_angle=0.0):
        """
        初始化轴承几何参数（默认使用6205轴承参数）
        """
        self.ball_diameter = ball_diameter      # 滚动体直径 (mm)
        self.pitch_diameter = pitch_diameter    # 节圆直径 (mm)
        self.num_balls = num_balls             # 滚动体数量
        self.contact_angle = contact_angle     # 接触角 (弧度)
        
    def calculate_bpfo_order(self):
        """计算外圈故障特征阶次"""
        return (self.num_balls / 2) * (1 - (self.ball_diameter / self.pitch_diameter) * np.cos(self.contact_angle))
    
    def calculate_bpfi_order(self):
        """计算内圈故障特征阶次"""
        return (self.num_balls / 2) * (1 + (self.ball_diameter / self.pitch_diameter) * np.cos(self.contact_angle))
    
    def calculate_bsf_order(self):
        """计算滚动体故障特征阶次"""
        bd_pd_ratio = self.ball_diameter / self.pitch_diameter
        return (self.pitch_diameter / (2 * self.ball_diameter)) * (1 - (bd_pd_ratio * np.cos(self.contact_angle))**2)
    
    def calculate_ftf_order(self):
        """计算保持架故障特征阶次"""
        return 0.5 * (1 - (self.ball_diameter / self.pitch_diameter) * np.cos(self.contact_angle))


class PhysicsInvariantFeatureExtractor:
    """
    物理不变特征提取器
    基于DPICEN思想，提取15-20维真正的物理不变特征
    """
    
    def __init__(self, sample_length=1024, sample_rate=12000):
        self.sample_length = sample_length
        self.sample_rate = sample_rate
        self.epsilon = 1e-8
        
        # 轴承几何参数
        self.bearing_geometry = BearingGeometry()
        
        # 特征维度配置
        self.order_features_dim = 5      # 阶次域特征
        self.amplitude_features_dim = 4   # 载荷归一化幅值特征
        self.energy_features_dim = 6     # 相对能量特征
        self.geometry_features_dim = 3   # 几何不变特征
        self.wavelet_features_dim = 2    # 小波包特征
        self.composite_features_dim = 3  # 复合故障特征
        
        self.total_features_dim = (self.order_features_dim + 
                                 self.amplitude_features_dim + 
                                 self.energy_features_dim + 
                                 self.geometry_features_dim + 
                                 self.wavelet_features_dim +
                                 self.composite_features_dim)  # 23维

    def extract_physics_invariant_features(self, signal: torch.Tensor, 
                                          rotation_freq: Optional[torch.Tensor] = None,
                                          load: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        提取物理不变特征
        
        Args:
            signal: 输入信号 [batch_size, 1, sample_length] 或 [batch_size, sample_length]
            rotation_freq: 转频 [batch_size] 或标量，单位Hz
            load: 载荷 [batch_size] 或标量，相对值
            
        Returns:
            features: 物理不变特征 [batch_size, 20]
        """
        if signal.dim() == 3:
            signal = signal.squeeze(1)  # [batch_size, sample_length]
        
        batch_size = signal.size(0)
        
        # 如果没有提供转频，使用默认值（假设转频已归一化）
        if rotation_freq is None:
            rotation_freq = torch.ones(batch_size, device=signal.device) * 25.0  # 1500rpm/60
        elif rotation_freq.dim() == 0:
            rotation_freq = rotation_freq.unsqueeze(0).expand(batch_size)
        
        # 如果没有提供载荷，使用单位载荷
        if load is None:
            load = torch.ones(batch_size, device=signal.device)
        elif load.dim() == 0:
            load = load.unsqueeze(0).expand(batch_size)
        
        # 1. 提取阶次域特征（5维）
        order_features = self._extract_order_domain_features(signal, rotation_freq)
        
        # 2. 提取载荷归一化幅值特征（4维）
        amplitude_features = self._extract_load_normalized_amplitudes(signal, load)
        
        # 3. 提取相对能量特征（6维）
        energy_features = self._extract_relative_energy_features(signal)
        
        # 4. 提取几何不变特征（3维）
        geometry_features = self._extract_geometry_invariant_features(signal)
        
        # 5. 提取小波包特征（2维）
        wavelet_features = self._extract_wavelet_packet_features(signal)
        
        # 6. 针对复合故障的增强特征（3维）
        composite_features = self._extract_composite_fault_features(signal, rotation_freq)
        
        # 合并所有特征
        all_features = torch.cat([
            order_features,
            amplitude_features,
            energy_features,
            geometry_features,
            wavelet_features,
            composite_features
        ], dim=1)
        
        # 数值稳定性检查
        all_features = self._ensure_numerical_stability(all_features)
        
        return all_features

    def _extract_order_domain_features(self, signal: torch.Tensor, 
                                     rotation_freq: torch.Tensor) -> torch.Tensor:
        """提取阶次域特征（转速不变）"""
        batch_size = signal.size(0)
        features = []
        
        for i in range(batch_size):
            single_signal = signal[i]
            single_rotation_freq = rotation_freq[i].item()
            
            # 转换到阶次域
            order_spectrum = self._to_order_domain(single_signal, single_rotation_freq)
            
            # 理论故障特征阶次
            bpfo_order = self.bearing_geometry.calculate_bpfo_order()
            bpfi_order = self.bearing_geometry.calculate_bpfi_order()
            bsf_order = self.bearing_geometry.calculate_bsf_order()
            ftf_order = self.bearing_geometry.calculate_ftf_order()
            
            # 提取故障特征能量比值
            bpfo_energy = self._extract_order_energy(order_spectrum, bpfo_order)
            bpfi_energy = self._extract_order_energy(order_spectrum, bpfi_order)
            bsf_energy = self._extract_order_energy(order_spectrum, bsf_order)
            ftf_energy = self._extract_order_energy(order_spectrum, ftf_order)
            
            # 计算谐波能量比
            harmonic_ratio = self._calculate_harmonic_energy_ratio(order_spectrum, bpfo_order)
            
            single_features = torch.tensor([
                bpfo_energy, bpfi_energy, bsf_energy, ftf_energy, harmonic_ratio
            ], device=signal.device)
            
            features.append(single_features)
        
        return torch.stack(features)
    
    def _to_order_domain(self, signal: torch.Tensor, rotation_freq: float) -> torch.Tensor:
        """转换到阶次域（消除转速影响）"""
        # FFT变换
        fft_signal = torch.fft.fft(signal)
        magnitude = torch.abs(fft_signal[:len(signal)//2])
        
        # 频率轴
        freq_axis = torch.linspace(0, self.sample_rate/2, len(magnitude), device=signal.device)
        
        # 转换为阶次轴（频率/转频）
        order_axis = freq_axis / (rotation_freq + self.epsilon)
        
        return magnitude, order_axis
    
    def _extract_order_energy(self, order_spectrum_data, target_order: float, bandwidth: float = 0.3) -> float:
        """提取指定阶次附近的能量"""
        magnitude, order_axis = order_spectrum_data
        
        # 找到目标阶次附近的频谱能量（减小带宽以提高精度）
        mask = (order_axis >= target_order - bandwidth) & (order_axis <= target_order + bandwidth)
        if mask.sum() == 0:
            # 如果没有找到，扩大搜索范围
            mask = (order_axis >= target_order - 1.0) & (order_axis <= target_order + 1.0)
            
        if mask.sum() == 0:
            return 0.1  # 返回一个小的默认值而不是0
        
        target_energy = torch.sum(magnitude[mask] ** 2)
        total_energy = torch.sum(magnitude ** 2) + self.epsilon
        
        # 使用相对能量比，并添加数值稳定性
        energy_ratio = (target_energy / total_energy).item()
        return max(0.01, min(1.0, energy_ratio))  # 限制在合理范围内
    
    def _calculate_harmonic_energy_ratio(self, order_spectrum_data, fundamental_order: float) -> float:
        """计算谐波能量比"""
        magnitude, order_axis = order_spectrum_data
        
        # 基频能量
        fundamental_energy = self._extract_order_energy(order_spectrum_data, fundamental_order)
        
        # 二次谐波能量
        second_harmonic_energy = self._extract_order_energy(order_spectrum_data, 2 * fundamental_order)
        
        # 谐波比 - 使用更稳定的计算方式
        harmonic_ratio = second_harmonic_energy / (fundamental_energy + self.epsilon)
        
        # 限制在合理范围内，避免极值
        return max(0.01, min(5.0, harmonic_ratio))

    def _extract_load_normalized_amplitudes(self, signal: torch.Tensor, 
                                          load: torch.Tensor) -> torch.Tensor:
        """提取载荷归一化的幅值特征"""
        batch_size = signal.size(0)
        
        # 基础时域统计量
        rms_val = torch.sqrt(torch.mean(signal ** 2, dim=1))
        peak_val = torch.max(torch.abs(signal), dim=1).values
        mean_abs = torch.mean(torch.abs(signal), dim=1)
        std_val = torch.std(signal, dim=1)
        
        # 载荷归一化指数（基于Hertz接触理论）
        load_exp = 0.33  # Load^(1/3) 关系
        normalized_load = load ** load_exp + self.epsilon
        
        # 载荷归一化幅值特征
        normalized_rms = rms_val / normalized_load
        normalized_peak = peak_val / normalized_load
        
        # 形状因子（载荷不变）
        shape_factor = rms_val / (mean_abs + self.epsilon)
        crest_factor = peak_val / (rms_val + self.epsilon)
        
        amplitude_features = torch.stack([
            normalized_rms, normalized_peak, shape_factor, crest_factor
        ], dim=1)
        
        return amplitude_features

    def _extract_relative_energy_features(self, signal: torch.Tensor) -> torch.Tensor:
        """提取相对能量分布特征"""
        batch_size = signal.size(0)
        
        # FFT变换
        fft_signal = torch.fft.fft(signal, dim=1)
        magnitude = torch.abs(fft_signal[:, :signal.size(1)//2])
        
        # 将频谱分为6个频带
        num_bands = 6
        band_size = magnitude.size(1) // num_bands
        
        band_energies = []
        for i in range(num_bands):
            start_idx = i * band_size
            end_idx = (i + 1) * band_size if i < num_bands - 1 else magnitude.size(1)
            band_energy = torch.sum(magnitude[:, start_idx:end_idx] ** 2, dim=1)
            band_energies.append(band_energy)
        
        band_energies = torch.stack(band_energies, dim=1)
        
        # 归一化为相对能量
        total_energy = torch.sum(band_energies, dim=1, keepdim=True) + self.epsilon
        relative_energies = band_energies / total_energy
        
        return relative_energies

    def _extract_geometry_invariant_features(self, signal: torch.Tensor) -> torch.Tensor:
        """提取几何不变特征"""
        batch_size = signal.size(0)
        
        # 无量纲时域特征
        normalized_signal = signal - torch.mean(signal, dim=1, keepdim=True)
        std_signal = torch.std(signal, dim=1, keepdim=True) + self.epsilon
        normalized_signal = normalized_signal / std_signal
        
        # 偏度（三阶矩）
        skewness = torch.mean(normalized_signal ** 3, dim=1)
        
        # 峭度（四阶矩）
        kurtosis = torch.mean(normalized_signal ** 4, dim=1) - 3.0
        
        # 波形因子
        rms_val = torch.sqrt(torch.mean(signal ** 2, dim=1))
        mean_abs = torch.mean(torch.abs(signal), dim=1) + self.epsilon
        waveform_factor = rms_val / mean_abs
        
        geometry_features = torch.stack([skewness, kurtosis, waveform_factor], dim=1)
        
        return geometry_features

    def _extract_wavelet_packet_features(self, signal: torch.Tensor) -> torch.Tensor:
        """提取小波包特征（简化版）"""
        batch_size = signal.size(0)
        
        # 使用滤波器组模拟小波包分解
        # 低频部分
        low_freq_filter = torch.ones(8, device=signal.device) / 8
        low_freq_signal = F.conv1d(
            signal.unsqueeze(1), 
            low_freq_filter.view(1, 1, -1), 
            padding=4
        ).squeeze(1)
        low_freq_energy = torch.mean(low_freq_signal ** 2, dim=1)
        
        # 高频部分  
        high_freq_filter = torch.tensor([-1, 1], device=signal.device, dtype=torch.float32)
        high_freq_signal = F.conv1d(
            signal.unsqueeze(1),
            high_freq_filter.view(1, 1, -1),
            padding=1
        ).squeeze(1)
        high_freq_energy = torch.mean(high_freq_signal ** 2, dim=1)
        
        # 相对能量比
        total_energy = low_freq_energy + high_freq_energy + self.epsilon
        low_freq_ratio = low_freq_energy / total_energy
        high_freq_ratio = high_freq_energy / total_energy
        
        wavelet_features = torch.stack([low_freq_ratio, high_freq_ratio], dim=1)
        
        return wavelet_features
    
    def _extract_composite_fault_features(self, signal: torch.Tensor, 
                                        rotation_freq: torch.Tensor) -> torch.Tensor:
        """
        提取复合故障特征 - 专门针对内外圈同时故障的情况
        
        复合故障的特点：
        1. 内外圈故障频率同时存在
        2. 频率成分相互调制
        3. 冲击特征叠加
        """
        batch_size = signal.size(0)
        features = []
        
        for i in range(batch_size):
            single_signal = signal[i]
            single_rotation_freq = rotation_freq[i].item()
            
            # 计算理论故障频率
            bpfi_freq = single_rotation_freq * self.bearing_geometry.calculate_bpfi_order()  # 内圈
            bpfo_freq = single_rotation_freq * self.bearing_geometry.calculate_bpfo_order()  # 外圈
            
            # FFT分析
            fft_signal = torch.fft.fft(single_signal)
            freqs = torch.fft.fftfreq(len(single_signal), 1/self.sample_rate)
            magnitude = torch.abs(fft_signal)
            
            # 1. 内外圈故障频率交互作用强度
            bpfi_idx = torch.argmin(torch.abs(freqs - bpfi_freq))
            bpfo_idx = torch.argmin(torch.abs(freqs - bpfo_freq))
            
            bpfi_magnitude = magnitude[bpfi_idx]
            bpfo_magnitude = magnitude[bpfo_idx]
            
            # 交互作用强度 = 两个故障频率幅值的乘积归一化
            total_energy = torch.sum(magnitude ** 2) + self.epsilon
            interaction_strength = (bpfi_magnitude * bpfo_magnitude) / total_energy
            
            # 2. 调制深度 - 内外圈故障频率的差频成分
            diff_freq = abs(bpfi_freq - bpfo_freq)
            diff_idx = torch.argmin(torch.abs(freqs - diff_freq))
            modulation_depth = magnitude[diff_idx] / total_energy
            
            # 3. 冲击特征叠加度 - 峭度与偏度的比值
            # 复合故障会产生更复杂的冲击模式
            signal_mean = torch.mean(single_signal)
            signal_std = torch.std(single_signal) + self.epsilon
            signal_centered = single_signal - signal_mean
            
            # 计算四阶矩和三阶矩
            fourth_moment = torch.mean((signal_centered / signal_std) ** 4)
            third_moment = torch.mean((signal_centered / signal_std) ** 3)
            
            # 峭度和偏度
            kurtosis = fourth_moment - 3.0  # 标准峭度
            skewness = third_moment
            
            # 冲击复杂度指标
            impact_complexity = torch.abs(kurtosis) / (torch.abs(skewness) + self.epsilon)
            
            single_features = torch.tensor([
                interaction_strength.item(),
                modulation_depth.item(), 
                impact_complexity.item()
            ], device=signal.device)
            
            features.append(single_features)
        
        composite_features = torch.stack(features, dim=0)
        
        # 归一化处理
        composite_features = self._safe_normalize(composite_features)
        
        return composite_features

    def _ensure_numerical_stability(self, features: torch.Tensor) -> torch.Tensor:
        """确保数值稳定性"""
        # 检查NaN和Inf
        features = torch.where(torch.isnan(features), torch.zeros_like(features), features)
        features = torch.where(torch.isinf(features), torch.ones_like(features), features)
        
        # 限制数值范围
        features = torch.clamp(features, -1e6, 1e6)
        
        return features
    
    def get_feature_names(self) -> list:
        """获取特征名称列表"""
        names = []
        
        # 阶次域特征
        names.extend(['BPFO_energy', 'BPFI_energy', 'BSF_energy', 'FTF_energy', 'Harmonic_ratio'])
        
        # 载荷归一化幅值特征
        names.extend(['Normalized_RMS', 'Normalized_Peak', 'Shape_factor', 'Crest_factor'])
        
        # 相对能量特征
        names.extend([f'Energy_band_{i+1}' for i in range(6)])
        
        # 几何不变特征
        names.extend(['Skewness', 'Kurtosis', 'Waveform_factor'])
        
        # 小波包特征
        names.extend(['Low_freq_ratio', 'High_freq_ratio'])
        
        # 复合故障特征
        names.extend(['Inner_Outer_interaction', 'Modulation_depth', 'Impact_complexity'])
        
        return names
    
    def analyze_feature_invariance(self, signals: torch.Tensor, 
                                 rotation_freqs: torch.Tensor,
                                 loads: torch.Tensor) -> Dict:
        """分析特征不变性"""
        with torch.no_grad():
            features = self.extract_physics_invariant_features(signals, rotation_freqs, loads)
            
            # 计算特征的变异系数
            feature_means = torch.mean(features, dim=0)
            feature_stds = torch.std(features, dim=0)
            coefficients_of_variation = feature_stds / (feature_means.abs() + self.epsilon)
            
            feature_names = self.get_feature_names()
            
            invariance_analysis = {}
            for i, name in enumerate(feature_names):
                invariance_analysis[name] = {
                    'mean': feature_means[i].item(),
                    'std': feature_stds[i].item(),
                    'cv': coefficients_of_variation[i].item(),
                    'invariance_score': 1.0 / (1.0 + coefficients_of_variation[i].item())
                }
            
            return invariance_analysis

    def _safe_normalize(self, x, dim=1):
        """安全的标准化操作"""
        mean = torch.mean(x, dim=dim, keepdim=True)
        std = torch.std(x, dim=dim, keepdim=True)
        std = torch.where(std < self.epsilon, torch.ones_like(std), std)
        return (x - mean) / std
    
    def _check_and_fix_tensor(self, tensor, default_value=0.0):
        """检查并修复张量中的异常值"""
        # 检查NaN
        if torch.isnan(tensor).any():
            tensor = torch.where(torch.isnan(tensor),
                                 torch.full_like(tensor, default_value), tensor)
        
        # 检查无穷值
        if torch.isinf(tensor).any():
            tensor = torch.where(torch.isinf(tensor),
                                 torch.full_like(tensor, default_value), tensor)
        
        return tensor

    # 保持向后兼容的接口
    def extract_time_domain_features(self, signal):
        """提取时域特征 [8维] - 增强数值稳定版"""
        x = signal.squeeze(1)  # [B, L]

        # 基础统计特征
        mean_val = torch.mean(x, dim=1)
        std_val = torch.std(x, dim=1) + self.epsilon
        rms = torch.sqrt(torch.mean(x ** 2, dim=1) + self.epsilon)
        peak_val = torch.max(torch.abs(x), dim=1).values

        # 标准化信号用于高阶矩计算
        normalized = self._safe_normalize(x, dim=1)
        normalized = torch.clamp(normalized, -5, 5)  # 限制范围

        # 高阶矩特征
        skewness = torch.mean(normalized ** 3, dim=1)
        kurtosis = torch.mean(normalized ** 4, dim=1) - 3
        eighth_moment = torch.mean(torch.clamp(normalized ** 8, max=100), dim=1)

        # 形状因子
        mean_abs = torch.mean(torch.abs(x), dim=1) + self.epsilon
        shape_factor = rms / mean_abs

        # 组合特征
        time_features = torch.stack([
            mean_val, std_val, rms, peak_val,
            skewness, kurtosis, eighth_moment, shape_factor
        ], dim=1)

        # 最终检查和修复
        time_features = self._check_and_fix_tensor(time_features)
        time_features = torch.clamp(time_features, -1e6, 1e6)

        # 向后兼容：返回物理不变特征的前8维作为时域特征
        physics_features = self.extract_physics_invariant_features(signal)
        
        # 从20维特征中提取8维时域特征（幅值特征+几何特征+部分能量特征）
        time_domain_features = torch.cat([
            physics_features[:, 5:9],   # 载荷归一化幅值特征(4维)
            physics_features[:, 15:18], # 几何不变特征(3维)
            physics_features[:, 18:19]  # 小波低频比例(1维)
        ], dim=1)
        
        return time_domain_features

    def extract_frequency_domain_features(self, signal, rotation_freq=None):
        """向后兼容：从物理不变特征中提取频域特征"""
        # 提取物理不变特征
        physics_features = self.extract_physics_invariant_features(signal, rotation_freq)
        
        # 从20维特征中提取12维频域特征（阶次域+能量特征+小波特征）
        freq_domain_features = torch.cat([
            physics_features[:, 0:5],   # 阶次域特征(5维)
            physics_features[:, 9:15],  # 相对能量特征(6维)
            physics_features[:, 19:20]  # 小波高频比例(1维)
        ], dim=1)
        
        return freq_domain_features

    def extract_time_frequency_features(self, signal):
        """向后兼容：从物理不变特征中提取时频特征"""
        # 提取物理不变特征
        physics_features = self.extract_physics_invariant_features(signal)
        
        # 从20维特征中提取5维时频特征（部分能量特征）
        tf_features = physics_features[:, 10:15]  # 相对能量特征的后5维
        
        return tf_features


class SourceFeatureProtector(nn.Module):
    """源域特征保护器 - 防止过度域对齐"""

    def __init__(self, feature_dim, protection_ratio=0.8):
        super().__init__()
        self.feature_dim = feature_dim
        self.protection_ratio = protection_ratio
        self.feature_memory = None

    def forward(self, source_features):
        """保护源域特征的核心维度"""
        if self.training:
            # 训练时：记录重要特征
            if self.feature_memory is None:
                self.feature_memory = source_features.detach().mean(dim=0)
            else:
                # 指数移动平均更新
                self.feature_memory = 0.9 * self.feature_memory + 0.1 * source_features.detach().mean(dim=0)

        # 保护机制：保持与记忆特征的相似性
        if self.feature_memory is not None:
            protected_features = source_features.clone()
            # 软约束：不完全限制，但引导保持相似性
            memory_similarity = F.cosine_similarity(
                source_features,
                self.feature_memory.unsqueeze(0).expand_as(source_features),
                dim=1
            )

            # 对相似性低的样本进行轻微调整
            low_similarity_mask = memory_similarity < self.protection_ratio
            if low_similarity_mask.any():
                correction = 0.1 * (self.feature_memory.unsqueeze(0) - source_features)
                protected_features[low_similarity_mask] += correction[low_similarity_mask]

            return protected_features

        return source_features


class AlignmentScheduler:
    """对齐强度调度器"""

    def __init__(self, warmup_ratio=0.2, stable_ratio=0.6, max_strength=0.8):
        self.warmup_ratio = warmup_ratio
        self.stable_ratio = stable_ratio
        self.max_strength = max_strength

    def get_strength(self, epoch, max_epochs):
        """获取当前epoch的对齐强度"""
        progress = epoch / max_epochs

        if progress < self.warmup_ratio:
            # 预热阶段：不对齐
            return 0.0
        elif progress < self.stable_ratio:
            # 增长阶段：平滑增长
            growth_progress = (progress - self.warmup_ratio) / (self.stable_ratio - self.warmup_ratio)
            return self.max_strength * (1 - np.cos(np.pi * growth_progress)) / 2
        else:
            # 稳定阶段：固定强度
            return self.max_strength


class EnhancedMultiLevelPhysicalEncoder(nn.Module):
    """
    物理不变特征编码器 - 基于DPICEN思想重构
    输出20维真正的物理不变特征，而非256维伪特征
    """

    def __init__(self, config):
        super(EnhancedMultiLevelPhysicalEncoder, self).__init__()
        self.config = config
        
        # 使用新的物理不变特征提取器
        self.feature_extractor = PhysicsInvariantFeatureExtractor(
            sample_length=getattr(config, 'sample_length', 1024),
            sample_rate=getattr(config, 'sample_rate', 12000)
        )
        
        # 更新输出维度为20维（物理不变特征维度）
        self.physics_feature_dim = self.feature_extractor.total_features_dim  # 20
        
        # 轻量级编码器网络（直接处理20维物理特征）
        self.physics_encoder = nn.Sequential(
            nn.Linear(self.physics_feature_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(getattr(config, 'dropout_rate', 0.1)),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Dropout(getattr(config, 'dropout_rate', 0.1)),
            nn.Linear(32, getattr(config, 'output_dim', 20))
        )
        
        # 物理一致性投影器
        self.consistency_projector = nn.Linear(
            getattr(config, 'output_dim', 20), 
            getattr(config, 'output_dim', 20)
        )

        self._initialize_weights()
        
        print(f"PhysicsInvariantEncoder initialized:")
        print(f"  - Input: 20-dim physics invariant features")
        print(f"  - Output: {getattr(config, 'output_dim', 20)}-dim encoded features")
        print(f"  - Feature extractor: {self.physics_feature_dim} raw features")

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, signal, rotation_freq=None, load=None):
        """
        前向传播 - 物理不变特征提取版
        
        Args:
            signal: 输入信号 [batch_size, 1, sample_length]
            rotation_freq: 转频 [batch_size] 或标量 (可选)
            load: 载荷 [batch_size] 或标量 (可选)
        
        Returns:
            physical_code: 编码后的物理特征 [batch_size, output_dim]
            consistency_code: 一致性特征 [batch_size, output_dim]
        """
        # 提取20维物理不变特征
        physics_features = self.feature_extractor.extract_physics_invariant_features(
            signal, rotation_freq, load
        )
        
        # 编码到指定维度
        physical_code = self.physics_encoder(physics_features)
        
        # 一致性投影（用于域间约束）
        consistency_code = self.consistency_projector(physical_code)

        return physical_code, consistency_code

    def compute_physics_consistency_loss(self, source_signal, target_signal, 
                                       source_params=None, target_params=None):
        """计算物理一致性损失"""
        source_rotation_freq = source_params.get('rotation_freq') if source_params else None
        source_load = source_params.get('load') if source_params else None
        target_rotation_freq = target_params.get('rotation_freq') if target_params else None  
        target_load = target_params.get('load') if target_params else None
        
        source_code, source_consistency = self.forward(source_signal, source_rotation_freq, source_load)
        target_code, target_consistency = self.forward(target_signal, target_rotation_freq, target_load)

        # 物理特征应该在不同域间保持相似性
        consistency_loss = F.mse_loss(source_consistency, target_consistency)

        return consistency_loss
    
    def get_feature_names(self) -> list:
        """获取特征名称列表"""
        return self.feature_extractor.get_feature_names()
    
    def analyze_feature_invariance(self, signals: torch.Tensor, 
                                 rotation_freqs: torch.Tensor,
                                 loads: torch.Tensor) -> Dict:
        """分析特征不变性"""
        return self.feature_extractor.analyze_feature_invariance(signals, rotation_freqs, loads)

    def get_feature_importance(self, signal, rotation_freq=None, load=None):
        """获取特征重要性 - 基于物理不变特征"""
        with torch.no_grad():
            # 提取20维物理不变特征
            physics_features = self.feature_extractor.extract_physics_invariant_features(
                signal, rotation_freq, load
            )
            
            # 分析各类特征的重要性
            feature_names = self.feature_extractor.get_feature_names()
            
            # 按特征类型分组计算重要性
            order_importance = torch.norm(physics_features[:, :5], dim=1).mean().item()
            amplitude_importance = torch.norm(physics_features[:, 5:9], dim=1).mean().item()
            energy_importance = torch.norm(physics_features[:, 9:15], dim=1).mean().item()
            geometry_importance = torch.norm(physics_features[:, 15:18], dim=1).mean().item()
            wavelet_importance = torch.norm(physics_features[:, 18:20], dim=1).mean().item()

            # 防止NaN
            total = (order_importance + amplitude_importance + energy_importance + 
                    geometry_importance + wavelet_importance)
            if total == 0 or np.isnan(total):
                return {
                    'order_domain': 0.2,
                    'amplitude_features': 0.2,
                    'energy_features': 0.2,
                    'geometry_features': 0.2,
                    'wavelet_features': 0.2,
                    'raw_values': {
                        'order': 0.2, 'amplitude': 0.2, 'energy': 0.2,
                        'geometry': 0.2, 'wavelet': 0.2
                    }
                }

            return {
                'order_domain': order_importance / total,
                'amplitude_features': amplitude_importance / total,
                'energy_features': energy_importance / total,
                'geometry_features': geometry_importance / total,
                'wavelet_features': wavelet_importance / total,
                'raw_values': {
                    'order': order_importance,
                    'amplitude': amplitude_importance,
                    'energy': energy_importance,
                    'geometry': geometry_importance,
                    'wavelet': wavelet_importance
                }
            }


# ===== 向后兼容接口 =====
# 保持与原有代码的兼容性，避免破坏现有调用

class PhysicsInvariantConfig:
    """物理不变特征提取器配置类"""
    
    def __init__(self):
        self.sample_length = 1024
        self.sample_rate = 12000
        self.output_dim = 20  # 从256维降到20维
        self.dropout_rate = 0.1
        
        # 为了兼容性，保留原有的配置项
        self.time_hidden_dim = 16
        self.freq_hidden_dim = 16 
        self.tf_hidden_dim = 16


# 向后兼容的类别名
EnhancedPhysicalFeatureExtractor = PhysicsInvariantFeatureExtractor