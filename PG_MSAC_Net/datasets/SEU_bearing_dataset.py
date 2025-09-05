"""
SEU轴承数据集处理模块 - 灵活工况配置版本
支持更多工况组合的跨域测试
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


class SEUBearingDataset(Dataset):
    """SEU轴承数据集类 - 灵活工况配置版本"""

    def __init__(self,
                 data_path: str,
                 frequency: str = '20',
                 load: str = '0',
                 shot: int = 5,
                 sample_len: int = 1024,
                 normalize_type: str = 'mean~std',
                 overlap: float = 0.5,
                 mode: str = 'train',
                 fault_types: List[str] = None,
                 channel_to_use: int = 3,
                 cache_data: bool = True):
        """初始化SEU轴承数据集"""
        self.data_path = Path(data_path)
        self.frequency = frequency
        self.load = load
        self.shot = shot
        self.sample_len = sample_len
        self.normalize_type = normalize_type
        self.overlap = overlap
        self.mode = mode
        self.cache_data = cache_data
        self.channel_to_use = channel_to_use

        if fault_types is None:
            self.fault_types = ['health', 'ball', 'inner', 'outer', 'comb']
        else:
            self.fault_types = fault_types

        self.num_classes = len(self.fault_types)
        self.class_to_idx = {fault: idx for idx, fault in enumerate(self.fault_types)}
        self.idx_to_class = {idx: fault for fault, idx in self.class_to_idx.items()}

        print(f" Preloading SEU {mode} data ({frequency}HZ-{load}V) into memory...")
        print(f"   故障类型: {self.fault_types}")
        print(f"   使用通道: {self.channel_to_use}")

        # 验证文件存在性
        self._verify_files_exist()

        self.data, self.labels = self._load_data()
        print(f" Preloaded {len(self.data) if self.data is not None else 0} SEU samples into memory")

    def _get_file_path(self, fault_type: str) -> Path:
        """根据故障类型获取文件路径"""
        filename = f"{fault_type}_{self.frequency}_{self.load}.csv"
        file_path = self.data_path / filename

        if file_path.exists():
            return file_path

        # Fallback for nested directories
        for found_path in self.data_path.rglob(filename):
            return found_path

        return file_path

    def _verify_files_exist(self):
        """验证所有需要的文件是否存在"""
        print(f" 验证SEU文件存在性 ({self.frequency}HZ-{self.load}V):")
        missing_files = []

        for fault_type in self.fault_types:
            file_path = self._get_file_path(fault_type)
            filename = f"{fault_type}_{self.frequency}_{self.load}.csv"

            if file_path.exists():
                file_size_kb = file_path.stat().st_size / 1024
                print(f"    {fault_type}: {filename} ({file_size_kb:.1f} KB)")
            else:
                print(f"    {fault_type}: {filename} - 文件不存在!")
                missing_files.append(f"{fault_type} -> {filename}")

        if missing_files:
            print(f"\n️ 发现缺失文件:")
            for missing in missing_files:
                print(f"     - {missing}")
            print(f"   数据路径: {self.data_path}")
            print(f"   请检查文件是否存在且命名正确")

    def _load_raw_file(self, file_path: Path) -> Optional[np.ndarray]:
        """加载原始文件数据"""
        try:
            if not file_path.exists():
                logger.error(f"File does not exist: {file_path}")
                return None

            #  根据文件特点选择分隔符
            filename = file_path.name
            if filename == 'ball_20_0.csv':
                sep = ','
            else:
                sep = '\t'

            # 读取数据，跳过前15行头部信息
            df = pd.read_csv(file_path, header=15, sep=sep)

            if df.shape[1] > self.channel_to_use:
                # 从第24500行开始读取数据
                signal = df.iloc[24499:, self.channel_to_use].values
                return signal.astype(np.float32)
            else:
                logger.error(f"Channel {self.channel_to_use} not available in {file_path.name}")
                return None

        except Exception as e:
            logger.error(f"Error loading {file_path}: {e}")
            return None

    def _load_data(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """加载数据"""
        all_data, all_labels = [], []

        for fault_idx, fault_type in enumerate(self.fault_types):
            file_path = self._get_file_path(fault_type)
            if not file_path.exists():
                print(f"   ️ 跳过 {fault_type}: 文件不存在")
                continue

            print(f"    处理 {fault_type}...")
            raw_data = self._load_raw_file(file_path)
            if raw_data is None:
                print(f"    {fault_type}: 数据加载失败")
                continue

            samples = self._generate_samples(raw_data)
            if samples.size == 0:
                print(f"    {fault_type}: 样本生成失败")
                continue

            # 采样策略
            if len(samples) < self.shot:
                indices = np.random.choice(len(samples), self.shot, replace=True)
                print(f"    {fault_type}: 重复采样 {len(samples)} -> {self.shot}")
            else:
                indices = np.random.choice(len(samples), self.shot, replace=False)
                print(f"    {fault_type}: 随机采样 {len(samples)} -> {self.shot}")

            all_data.append(samples[indices])
            all_labels.extend([fault_idx] * len(indices))
            print(f"    {fault_type}: 成功添加 {len(indices)} 个样本")

        if not all_data:
            print("    没有成功加载任何数据")
            return None, None

        data = np.vstack(all_data)
        labels = np.array(all_labels)
        data = self._normalize_data(data)

        print(f"    SEU数据加载完成: {data.shape[0]} 个样本")
        return data, labels

    def _generate_samples(self, raw_data: np.ndarray) -> np.ndarray:
        """从原始数据生成固定长度样本"""
        if len(raw_data) < self.sample_len:
            return np.array([])

        step = int(self.sample_len * (1 - self.overlap))
        if step == 0:
            step = 1

        num_samples = (len(raw_data) - self.sample_len) // step + 1
        samples = np.array([raw_data[i * step: i * step + self.sample_len] for i in range(num_samples)])
        return samples.astype(np.float32)

    def _normalize_data(self, data: np.ndarray) -> np.ndarray:
        """数据标准化"""
        if self.normalize_type == 'none' or data.size == 0:
            return data

        if self.normalize_type == 'mean~std':
            mean = np.mean(data, axis=1, keepdims=True)
            std = np.std(data, axis=1, keepdims=True)
            return (data - mean) / (std + 1e-8)

        elif self.normalize_type == 'min~max':
            min_val = np.min(data, axis=1, keepdims=True)
            max_val = np.max(data, axis=1, keepdims=True)
            range_val = max_val - min_val
            range_val[range_val == 0] = 1.0
            return (data - min_val) / range_val

        return data

    def __len__(self) -> int:
        return len(self.data) if self.data is not None else 0

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """获取单个样本"""
        if self.data is None or idx >= len(self.data):
            sample = np.zeros(self.sample_len, dtype=np.float32)
            label = 0
        else:
            sample = self.data[idx]
            label = self.labels[idx]

        sample_tensor = torch.from_numpy(sample).float().unsqueeze(0)
        label_tensor = torch.tensor(label).long()
        return sample_tensor, label_tensor

    def get_class_distribution(self) -> Dict[str, int]:
        """获取类别分布"""
        if self.labels is None:
            return {}
        unique, counts = np.unique(self.labels, return_counts=True)
        return {self.idx_to_class.get(k, "Unknown"): v for k, v in zip(unique, counts)}


def create_seu_dataloaders(
        data_path: str,
        source_frequency: str = '20',
        target_frequency: str = '30',
        source_load: str = '0',
        target_load: str = '2',
        source_shot: int = 50,
        target_shot: int = 5,
        sample_len: int = 1024,
        batch_size: int = 64,
        normalize_type: str = 'mean~std',
        num_workers: int = 4,
        fault_types: List[str] = None,
        channel_to_use: int = 3
) -> Dict[str, DataLoader]:
    """创建SEU数据集的数据加载器 - 灵活工况配置版本"""

    if not Path(data_path).exists():
        raise FileNotFoundError(f"Data path not found: {data_path}")

    print(f" 创建SEU数据加载器:")
    print(f"   源域: {source_frequency}HZ-{source_load}V -> 目标域: {target_frequency}HZ-{target_load}V")
    print(f"   故障类型: {fault_types if fault_types else ['health', 'ball', 'inner', 'outer', 'comb']}")
    print(f"   样本长度: {sample_len}")
    print(f"   源域每类样本: {source_shot}, 目标域每类样本: {target_shot}")

    pin_memory = torch.cuda.is_available()

    # DataLoader配置
    dataloader_kwargs = {
        'num_workers': num_workers,
        'pin_memory': pin_memory,
        'drop_last': False
    }

    # 只有当num_workers > 0时才设置多进程相关参数
    if num_workers > 0:
        dataloader_kwargs['persistent_workers'] = True
        dataloader_kwargs['prefetch_factor'] = 4

    # 计算8:2比例的测试集大小
    source_test_shot = int(source_shot * 0.25)  # 源域测试集为训练集的1/4，即总体的20%
    
    datasets = {
        'source_train': SEUBearingDataset(
            data_path, source_frequency, source_load, source_shot, sample_len,
            normalize_type, mode='train', fault_types=fault_types,
            channel_to_use=channel_to_use
        ),
        'source_test': SEUBearingDataset(
            data_path, source_frequency, source_load, source_test_shot, sample_len,
            normalize_type, mode='test', fault_types=fault_types,
            channel_to_use=channel_to_use
        ),
        'target': SEUBearingDataset(
            data_path, target_frequency, target_load, target_shot, sample_len,
            normalize_type, mode='test', fault_types=fault_types,
            channel_to_use=channel_to_use
        )
    }

    # 验证数据集
    valid_datasets = {}
    for key, ds in datasets.items():
        if len(ds) > 0:
            valid_datasets[key] = ds
            print(f" {key}: {len(ds)} samples")

            # 验证类别分布
            class_dist = ds.get_class_distribution()
            print(f"   类别分布: {class_dist}")
        else:
            print(f" {key}: 数据加载失败")

    if len(valid_datasets) < 3:
        available = list(valid_datasets.keys())
        missing = set(['source_train', 'source_test', 'target']) - set(available)
        raise ValueError(f"SEU数据集不完整。成功: {available}, 失败: {list(missing)}")

    dataloaders = {}
    for key, ds in valid_datasets.items():
        # 为训练集设置特殊参数
        current_kwargs = dataloader_kwargs.copy()
        if key == 'source_train':
            current_kwargs['shuffle'] = True
            current_kwargs['drop_last'] = True
        else:
            current_kwargs['shuffle'] = False
            current_kwargs['drop_last'] = False

        dataloaders[key] = DataLoader(ds, batch_size=batch_size, **current_kwargs)

    print(f" 所有SEU数据加载器创建成功")
    return dataloaders