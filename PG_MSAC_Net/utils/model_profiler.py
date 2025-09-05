"""
模型分析器 - 统计模型参数量、FLOPs等信息
"""

import torch
import torch.nn as nn
from typing import Dict, Any, Tuple, Optional
import numpy as np


class ModelProfiler:
    """模型性能分析器"""
    
    @staticmethod
    def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
        """
        统计模型参数量
        
        Args:
            model: PyTorch模型
            trainable_only: 是否只统计可训练参数
        
        Returns:
            参数数量
        """
        if trainable_only:
            return sum(p.numel() for p in model.parameters() if p.requires_grad)
        return sum(p.numel() for p in model.parameters())
    
    @staticmethod
    def get_model_size(model: nn.Module) -> Dict[str, float]:
        """
        获取模型大小信息
        
        Args:
            model: PyTorch模型
        
        Returns:
            包含模型大小信息的字典
        """
        total_params = ModelProfiler.count_parameters(model)
        trainable_params = ModelProfiler.count_parameters(model, trainable_only=True)
        
        # 计算模型大小（MB）
        param_size = 0
        buffer_size = 0
        
        for param in model.parameters():
            param_size += param.nelement() * param.element_size()
        
        for buffer in model.buffers():
            buffer_size += buffer.nelement() * buffer.element_size()
        
        size_mb = (param_size + buffer_size) / 1024 / 1024
        
        return {
            'total_params': total_params,
            'trainable_params': trainable_params,
            'non_trainable_params': total_params - trainable_params,
            'model_size_mb': size_mb,
            'param_size_mb': param_size / 1024 / 1024,
            'buffer_size_mb': buffer_size / 1024 / 1024,
        }
    
    @staticmethod
    def estimate_flops(model: nn.Module, input_shape: Tuple[int, ...]) -> int:
        """
        估算模型FLOPs（浮点运算次数）
        
        Args:
            model: PyTorch模型
            input_shape: 输入张量形状 (batch_size, channels, height, width) 或 (batch_size, sequence_length)
        
        Returns:
            FLOPs数量
        """
        def register_hooks(module):
            def hook(module, input, output):
                class_name = str(module.__class__).split(".")[-1].split("'")[0]
                module_idx = len(flops_dict)
                
                # 计算不同层的FLOPs
                if isinstance(module, nn.Conv1d):
                    out_h = output.shape[2]
                    kernel_size = module.kernel_size[0]
                    in_channels = module.in_channels
                    out_channels = module.out_channels
                    groups = module.groups
                    
                    flops = kernel_size * in_channels / groups * out_channels * out_h * input[0].shape[0]
                    
                elif isinstance(module, nn.Conv2d):
                    out_h, out_w = output.shape[2:]
                    kernel_h, kernel_w = module.kernel_size
                    in_channels = module.in_channels
                    out_channels = module.out_channels
                    groups = module.groups
                    
                    flops = kernel_h * kernel_w * in_channels / groups * out_channels * out_h * out_w * \
                           input[0].shape[0]
                
                elif isinstance(module, nn.Linear):
                    in_features = module.in_features
                    out_features = module.out_features
                    flops = in_features * out_features * input[0].shape[0]
                
                elif isinstance(module, nn.BatchNorm1d) or isinstance(module, nn.BatchNorm2d):
                    flops = input[0].numel()
                
                elif isinstance(module, nn.ReLU) or isinstance(module, nn.LeakyReLU) or \
                     isinstance(module, nn.ELU) or isinstance(module, nn.PReLU):
                    flops = input[0].numel()
                
                elif isinstance(module, nn.MaxPool1d) or isinstance(module, nn.MaxPool2d) or \
                     isinstance(module, nn.AvgPool1d) or isinstance(module, nn.AvgPool2d):
                    flops = output.numel()
                
                elif isinstance(module, nn.AdaptiveAvgPool1d) or isinstance(module, nn.AdaptiveAvgPool2d):
                    flops = input[0].numel()
                
                else:
                    flops = 0
                
                if flops > 0:
                    flops_dict[f"{class_name}_{module_idx}"] = flops
            
            if not isinstance(module, nn.Sequential) and \
               not isinstance(module, nn.ModuleList) and \
               not module == model:
                hooks.append(module.register_forward_hook(hook))
        
        # 准备输入
        device = next(model.parameters()).device
        dtype = next(model.parameters()).dtype
        
        if len(input_shape) == 2:  # 1D信号
            input_tensor = torch.zeros(input_shape, dtype=dtype, device=device)
        elif len(input_shape) == 3:  # 1D信号带通道
            input_tensor = torch.zeros(input_shape, dtype=dtype, device=device)
        elif len(input_shape) == 4:  # 2D图像
            input_tensor = torch.zeros(input_shape, dtype=dtype, device=device)
        else:
            raise ValueError(f"Unsupported input shape: {input_shape}")
        
        # 注册钩子
        hooks = []
        flops_dict = {}
        model.eval()
        model.apply(register_hooks)
        
        # 前向传播
        with torch.no_grad():
            _ = model(input_tensor)
        
        # 移除钩子
        for hook in hooks:
            hook.remove()
        
        total_flops = sum(flops_dict.values())
        return int(total_flops)
    
    @staticmethod
    def profile_model(model: nn.Module, input_shape: Tuple[int, ...], 
                     model_name: str = "Model") -> Dict[str, Any]:
        """
        全面分析模型
        
        Args:
            model: PyTorch模型
            input_shape: 输入形状
            model_name: 模型名称
        
        Returns:
            模型分析结果
        """
        print(f"\n{'='*60}")
        print(f"Model Profile: {model_name}")
        print(f"{'='*60}")
        
        # 获取模型大小
        size_info = ModelProfiler.get_model_size(model)
        
        # 估算FLOPs
        try:
            flops = ModelProfiler.estimate_flops(model, input_shape)
            gflops = flops / 1e9
        except Exception as e:
            print(f"Warning: Could not estimate FLOPs: {e}")
            flops = 0
            gflops = 0
        
        # 打印结果
        print(f"\n📊 Model Statistics:")
        print(f"  Total Parameters:      {size_info['total_params']:,}")
        print(f"  Trainable Parameters:  {size_info['trainable_params']:,}")
        print(f"  Non-trainable:         {size_info['non_trainable_params']:,}")
        print(f"  Model Size:            {size_info['model_size_mb']:.2f} MB")
        
        if flops > 0:
            print(f"\n⚡ Computational Cost:")
            print(f"  FLOPs:                {flops:,}")
            print(f"  GFLOPs:               {gflops:.3f}")
        
        # 计算每层参数
        print(f"\n🔍 Layer-wise Parameters:")
        for name, module in model.named_modules():
            if len(list(module.children())) == 0:  # 叶子节点
                params = sum(p.numel() for p in module.parameters())
                if params > 0:
                    print(f"  {name:40s}: {params:>12,} params")
        
        print(f"{'='*60}\n")
        
        return {
            'model_name': model_name,
            'total_params': size_info['total_params'],
            'trainable_params': size_info['trainable_params'],
            'model_size_mb': size_info['model_size_mb'],
            'flops': flops,
            'gflops': gflops,
            'input_shape': input_shape,
        }
    
    @staticmethod
    def format_number(num: float) -> str:
        """格式化大数字显示"""
        if num >= 1e9:
            return f"{num/1e9:.2f}B"
        elif num >= 1e6:
            return f"{num/1e6:.2f}M"
        elif num >= 1e3:
            return f"{num/1e3:.2f}K"
        else:
            return f"{num:.0f}"


def profile_pg_msac_net(model: nn.Module, sample_len: int = 1024) -> Dict[str, Any]:
    """
    专门为PG-MSAC-Net设计的模型分析函数
    
    Args:
        model: PG-MSAC-Net模型
        sample_len: 样本长度
    
    Returns:
        模型分析结果
    """
    # PG-MSAC-Net的输入形状：(batch_size, 1, sample_len)
    input_shape = (1, 1, sample_len)
    
    profiler = ModelProfiler()
    results = profiler.profile_model(model, input_shape, "PG-MSAC-Net")
    
    # 添加额外的统计信息
    results['sample_length'] = sample_len
    results['params_formatted'] = profiler.format_number(results['total_params'])
    results['flops_formatted'] = profiler.format_number(results['flops'])
    
    return results