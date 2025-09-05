"""
JNU轴承数据集处理模块 - 修复版本
解决类别预测集中和标签映射问题
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from typing import Tuple, Dict, List, Optional, Union
import warnings
import logging
from pathlib import Path
import pandas as pd

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)


class JNUBearingDataset(Dataset):
    """JNU轴承数据集类 - 修复标签映射和类别平衡问题"""

    def __init__(self,
                 data_path: str,
                 speed: int = 800,
                 shot: int = 5,
                 sample_len: int = 1024,
                 normalize_type: str = 'mean~std',
                 overlap: float = 0.5,
                 mode: str = 'train',
                 fault_types: List[str] = None,
                 cache_data: bool = True):

        self.data_path = Path(data_path)
        self.speed = speed
        self.shot = shot
        self.sample_len = sample_len
        self.normalize_type = normalize_type
        self.overlap = overlap
        self.mode = mode
        self.cache_data = cache_data

        # 关键修复：使用与文件系统一致的固定故障类型顺序
        if fault_types is None:
            self.fault_types = ['Normal', 'ib', 'tb', 'ob']  # 固定顺序
        else:
            self.fault_types = fault_types

        self.num_classes = len(self.fault_types)
        self.class_to_idx = {fault: idx for idx, fault in enumerate(self.fault_types)}
        self.idx_to_class = {idx: fault for fault, idx in self.class_to_idx.items()}

        # 关键修复：创建正确的文件映射关系
        self.file_map = self._create_file_mapping(speed)

        print(f"JNU数据集修复版初始化 ({mode} - {speed}rpm):")
        print(f"   故障类型(固定顺序): {self.fault_types}")
        print(f"   标签映射: {self.class_to_idx}")
        print(f"   文件映射: {self.file_map}")

        # 验证文件存在性
        self._verify_files_exist()

        #  强制加载所有类别的数据
        self.data, self.labels = self._load_data_with_balance_check()

        if self.data is not None and len(self.data) > 0:
            print(f"成功加载 {len(self.data)} 个样本")
            self._validate_final_data()
        else:
            raise RuntimeError(" JNU数据加载完全失败!")

    def _create_file_mapping(self, speed: int) -> Dict[str, str]:
        """创建正确的文件映射 - 修复版"""
        # 关键修复：根据实际文件系统创建映射
        file_map = {
            'Normal': f'n{speed}_3_2.csv',
            'ib': f'ib{speed}_2.csv',
            'tb': f'tb{speed}_2.csv',
            'ob': f'ob{speed}_2.csv'
        }
        return file_map

    def _verify_files_exist(self):
        """验证所有文件存在"""
        print(f"验证文件存在性:")
        all_exist = True

        for fault_type in self.fault_types:
            filename = self.file_map[fault_type]
            file_path = self.data_path / filename

            if file_path.exists():
                file_size_kb = file_path.stat().st_size / 1024
                print(f"   {fault_type} -> {filename} ({file_size_kb:.1f} KB)")
            else:
                print(f"    {fault_type} -> {filename} - 文件不存在!")
                all_exist = False

                # 尝试查找备选文件
                alternative_files = [
                    f'{fault_type.lower()}{self.speed}_2.csv',
                    f'{fault_type.lower()}{self.speed}.csv',
                    f'{fault_type[0].lower()}{self.speed}_2.csv',
                    f'{fault_type[0].lower()}{self.speed}.csv'
                ]

                for alt_file in alternative_files:
                    alt_path = self.data_path / alt_file
                    if alt_path.exists():
                        print(f"   找到备选文件: {alt_file}")
                        self.file_map[fault_type] = alt_file
                        all_exist = True
                        break

        if not all_exist:
            raise FileNotFoundError(f"部分JNU文件不存在，请检查数据路径: {self.data_path}")

    def _load_data_with_balance_check(self) -> Tuple[np.ndarray, np.ndarray]:
        """修复版数据加载 - 强制类别平衡"""
        all_data_list = []
        all_labels_list = []

        print(f"开始加载JNU数据 ({self.speed}rpm, {self.shot} shots per class):")

        # 按固定顺序加载每个类别
        for class_idx, fault_type in enumerate(self.fault_types):
            print(f"\n--- 处理类别 {class_idx}: {fault_type} ---")

            filename = self.file_map[fault_type]
            file_path = self.data_path / filename

            # 加载原始信号
            signal = self._load_signal_robust(file_path, fault_type)
            if signal is None:
                raise RuntimeError(f" 无法加载 {fault_type} 的信号数据")

            print(f"   信号加载成功: 长度 {len(signal)}")

            # 生成样本
            samples = self._generate_samples_safe(signal, fault_type)
            if len(samples) == 0:
                raise RuntimeError(f" 无法为 {fault_type} 生成样本")

            print(f"   样本生成成功: {len(samples)} 个样本")

            # 关键修复：确保每个类别都有准确的样本数量
            selected_samples = self._select_samples_deterministic(samples, fault_type)

            # 关键修复：确保标签正确性
            correct_labels = [class_idx] * len(selected_samples)

            all_data_list.append(selected_samples)
            all_labels_list.extend(correct_labels)

            print(f"   最终添加: {len(selected_samples)} 个样本，标签={class_idx}")

        # 合并所有数据
        if not all_data_list:
            raise RuntimeError(" 没有成功加载任何类别的数据")

        final_data = np.vstack(all_data_list)
        final_labels = np.array(all_labels_list, dtype=np.int64)

        print(f"\n数据合并完成:")
        print(f"   数据形状: {final_data.shape}")
        print(f"   标签形状: {final_labels.shape}")
        print(f"   标签范围: [{final_labels.min()}, {final_labels.max()}]")

        # 关键验证：确保标签分布正确
        unique_labels, counts = np.unique(final_labels, return_counts=True)
        print(f"   标签分布: {dict(zip(unique_labels, counts))}")

        # 验证每个类别都有数据
        expected_labels = set(range(self.num_classes))
        actual_labels = set(unique_labels)
        if expected_labels != actual_labels:
            missing = expected_labels - actual_labels
            raise RuntimeError(f" 缺失类别标签: {missing}")

        # 标准化数据
        normalized_data = self._normalize_data_safe(final_data)

        return normalized_data, final_labels

    def _load_signal_robust(self, file_path: Path, fault_type: str) -> Optional[np.ndarray]:
        """鲁棒的信号加载"""
        try:
            print(f"   加载文件: {file_path.name}")

            # 修复：更鲁棒的CSV读取
            try:
                # 方法1：无头部读取
                df = pd.read_csv(file_path, header=None, sep=',')
                if df.shape[1] > 0 and df.shape[0] > 1000:
                    # 取最后一列作为信号数据
                    signal = df.iloc[:, -1].values
                    print(f"      无头部读取成功: {signal.shape}")
                else:
                    raise Exception("数据维度不符合要求")
            except Exception as e:
                print(f"      无头部读取失败: {e}")

                # 方法2：有头部读取
                try:
                    df = pd.read_csv(file_path, sep=',')
                    if df.shape[1] > 0 and df.shape[0] > 1000:
                        signal = df.iloc[:, -1].values
                        print(f"      有头部读取成功: {signal.shape}")
                    else:
                        raise Exception("数据维度不符合要求")
                except Exception as e2:
                    print(f"      有头部读取失败: {e2}")
                    return None

            # 关键修复：数据清理和预处理
            if signal.ndim > 1:
                signal = signal.flatten()

            # 移除无效值
            signal = signal.astype(np.float32)
            signal = signal[~np.isnan(signal)]
            signal = signal[~np.isinf(signal)]

            if len(signal) < self.sample_len * 2:
                print(f"      信号长度不足: {len(signal)} < {self.sample_len * 2}")
                # 如果信号太短，进行重复填充
                repeat_times = (self.sample_len * 2) // len(signal) + 1
                signal = np.tile(signal, repeat_times)
                print(f"     信号重复填充到: {len(signal)}")

            print(f"      最终信号长度: {len(signal)}")
            return signal

        except Exception as e:
            print(f"      加载失败: {e}")
            return None

    def _generate_samples_safe(self, signal: np.ndarray, fault_type: str) -> np.ndarray:
        """安全的样本生成 - 确保足够的样本数量"""
        if len(signal) < self.sample_len:
            print(f"      {fault_type}: 信号长度不足")
            return np.array([])

        # 修复：使用更密集的采样以获得足够样本
        step = max(1, self.sample_len // 8)  # 更小的步长，确保更多样本

        samples = []
        start = 0

        while start + self.sample_len <= len(signal):
            sample = signal[start:start + self.sample_len]

            # 质量检查
            if not (np.isnan(sample).any() or np.isinf(sample).any()):
                if np.std(sample) > 1e-6:  # 确保有变化
                    samples.append(sample)

            start += step

        samples_array = np.array(samples, dtype=np.float32) if samples else np.array([])
        print(f"      {fault_type}: 生成 {len(samples_array)} 个样本")

        return samples_array

    def _select_samples_deterministic(self, samples: np.ndarray, fault_type: str) -> np.ndarray:
        """确定性样本选择 - 确保每个类别样本数量准确"""
        if len(samples) == 0:
            raise RuntimeError(f" {fault_type}: 没有可用样本")

        num_available = len(samples)

        if num_available >= self.shot:
            # 修复：使用随机采样而不是均匀采样，增加多样性
            indices = np.random.choice(num_available, self.shot, replace=False)
            selected = samples[indices]
            print(f"     {fault_type}: 随机选择 {self.shot}/{num_available} 个样本")
        else:
            # 重复采样
            indices = np.random.choice(num_available, self.shot, replace=True)
            selected = samples[indices]
            print(f"      {fault_type}: 重复采样 {self.shot} 个样本 (原有{num_available})")

        return selected

    def _normalize_data_safe(self, data: np.ndarray) -> np.ndarray:
        """安全的数据标准化"""
        if self.normalize_type == 'none' or data.size == 0:
            return data

        if self.normalize_type == 'mean~std':
            mean = np.mean(data, axis=1, keepdims=True)
            std = np.std(data, axis=1, keepdims=True)
            std = np.where(std < 1e-8, 1.0, std)
            normalized = (data - mean) / std

            # 检查标准化结果
            if np.isnan(normalized).any() or np.isinf(normalized).any():
                print(" 标准化产生无效值，使用原始数据")
                return data

            return normalized

        return data

    def _validate_final_data(self):
        """验证最终数据"""
        print(f"\n 最终数据验证:")

        # 检查数据形状
        print(f"   数据形状: {self.data.shape}")
        print(f"   标签形状: {self.labels.shape}")

        # 检查标签分布
        unique_labels, counts = np.unique(self.labels, return_counts=True)
        label_distribution = {}

        for label, count in zip(unique_labels, counts):
            fault_name = self.idx_to_class.get(int(label), f"Unknown_{label}")
            label_distribution[f"{fault_name}(label={label})"] = count

        print(f"   标签分布: {label_distribution}")

        # 验证每个类别
        expected_classes = set(range(self.num_classes))
        actual_classes = set(unique_labels)

        if expected_classes == actual_classes:
            print(f"    所有 {self.num_classes} 个类别都存在")
        else:
            missing = expected_classes - actual_classes
            extra = actual_classes - expected_classes
            if missing:
                print(f"    缺失类别: {missing}")
            if extra:
                print(f"    额外类别: {extra}")

        # 验证每类样本数量
        expected_samples_per_class = self.shot
        for class_idx in range(self.num_classes):
            actual_count = np.sum(self.labels == class_idx)
            fault_name = self.idx_to_class[class_idx]

            if actual_count == expected_samples_per_class:
                print(f"    {fault_name}: {actual_count} 样本 (期望: {expected_samples_per_class})")
            else:
                print(f"    {fault_name}: {actual_count} 样本 (期望: {expected_samples_per_class})")

        # 数据质量检查
        if np.isnan(self.data).any():
            raise RuntimeError(" 最终数据包含NaN值")
        if np.isinf(self.data).any():
            raise RuntimeError(" 最终数据包含无穷值")

        print(f"    数据质量检查通过")

    def __len__(self) -> int:
        return len(self.data) if self.data is not None else 0

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if idx >= len(self.data):
            raise IndexError(f"Index {idx} out of range for dataset size {len(self.data)}")

        sample = self.data[idx]
        label = self.labels[idx]

        #  关键验证：确保标签在有效范围内
        if not (0 <= label < self.num_classes):
            raise ValueError(f"Invalid label {label} for dataset with {self.num_classes} classes")

        sample_tensor = torch.from_numpy(sample).float().unsqueeze(0)
        label_tensor = torch.tensor(label, dtype=torch.long)

        return sample_tensor, label_tensor

    def get_class_distribution(self):
        """获取类别分布"""
        if self.labels is None:
            return {}

        distribution = {}
        for class_idx in range(self.num_classes):
            count = np.sum(self.labels == class_idx)
            fault_name = self.idx_to_class[class_idx]
            distribution[fault_name] = count

        return distribution


def create_jnu_dataloaders(
        data_path: str,
        source_speed: int,
        target_speed: int,
        source_shot: int,
        target_shot: int,
        sample_len: int,
        batch_size: int,
        normalize_type: str,
        num_workers: int,
        fault_types: List[str] = None
) -> Dict[str, DataLoader]:
    """创建JNU数据加载器 - 修复版本"""

    if not Path(data_path).exists():
        raise FileNotFoundError(f"JNU数据路径不存在: {data_path}")

    print(f"创建JNU数据加载器 (修复版):")
    print(f"   源域: {source_speed}rpm -> 目标域: {target_speed}rpm")
    print(f"   固定故障类型: ['Normal', 'ib', 'tb', 'ob']")
    print(f"   样本长度: {sample_len}")
    print(f"   源域每类样本: {source_shot}, 目标域每类样本: {target_shot}")

    # DataLoader配置
    pin_memory = torch.cuda.is_available()
    dataloader_kwargs = {'num_workers': num_workers, 'pin_memory': pin_memory}
    if num_workers > 0:
        dataloader_kwargs['prefetch_factor'] = 2
        dataloader_kwargs['persistent_workers'] = True

    # 创建数据集时强制验证
    datasets = {}

    try:
        print(f"\n创建源域训练集 ({source_speed}rpm)...")
        datasets['source_train'] = JNUBearingDataset(
            data_path, source_speed, source_shot, sample_len,
            normalize_type, mode='train'
        )

        # 计算8:2比例的测试集大小
        source_test_shot = int(source_shot * 0.25)  # 源域测试集为训练集的1/4，即总体的20%
        
        print(f"\n创建源域测试集 ({source_speed}rpm)...")
        datasets['source_test'] = JNUBearingDataset(
            data_path, source_speed, source_test_shot, sample_len,
            normalize_type, mode='test'
        )

        print(f"\n创建目标域集 ({target_speed}rpm)...")
        datasets['target'] = JNUBearingDataset(
            data_path, target_speed, target_shot, sample_len,
            normalize_type, mode='test'
        )

    except Exception as e:
        print(f" 数据集创建失败: {e}")
        raise

    # 严格验证所有数据集
    print(f"\n严格验证所有数据集:")
    valid_datasets = {}

    for key, ds in datasets.items():
        if len(ds) > 0:
            # 验证类别分布
            class_dist = ds.get_class_distribution()
            expected_per_class = ds.shot

            print(f"   {key}:")
            print(f"     总样本: {len(ds)}")
            print(f"     类别分布: {class_dist}")

            # 检查每个类别是否都有期望数量的样本
            all_classes_ok = True
            for fault_type in ['Normal', 'ib', 'tb', 'ob']:
                if fault_type not in class_dist or class_dist[fault_type] != expected_per_class:
                    print(f"      {fault_type}: 期望{expected_per_class}, 实际{class_dist.get(fault_type, 0)}")
                    all_classes_ok = False
                else:
                    print(f"      {fault_type}: {class_dist[fault_type]} 样本")

            if all_classes_ok:
                valid_datasets[key] = ds
                print(f"      {key} 验证通过")
            else:
                raise RuntimeError(f" {key} 数据集验证失败")
        else:
            raise RuntimeError(f" {key} 数据集为空")

    # 创建DataLoader
    dataloaders = {}
    for key, ds in valid_datasets.items():
        shuffle = (key == 'source_train')
        drop_last = (key == 'source_train')

        dataloaders[key] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            drop_last=drop_last,
            **dataloader_kwargs
        )

    print(f"\n 所有JNU数据加载器创建成功")
    print(f"验证摘要:")
    print(f"   - 源域训练: {len(valid_datasets['source_train'])} 样本")
    print(f"   - 源域测试: {len(valid_datasets['source_test'])} 样本")
    print(f"   - 目标域: {len(valid_datasets['target'])} 样本")

    return dataloaders