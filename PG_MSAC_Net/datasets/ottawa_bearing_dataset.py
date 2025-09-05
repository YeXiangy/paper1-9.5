# PG_MSAC_Net/datasets/ottawa_bearing_dataset.py

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import scipy.io as sio
from typing import Tuple, Dict, List
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


# ==================== 新增：数据增强辅助函数 ====================
def add_gaussian_noise(signal: np.ndarray, noise_level: float = 0.02) -> np.ndarray:
    """添加高斯噪声"""
    noise = np.random.normal(0, noise_level, signal.shape)
    return signal + noise


def time_shift(signal: np.ndarray, shift_range: float = 0.1) -> np.ndarray:
    """时间偏移"""
    shift = int(len(signal) * shift_range * (np.random.random() - 0.5))
    return np.roll(signal, shift)


def apply_data_augmentation(signal: np.ndarray) -> np.ndarray:
    """随机应用一种数据增强"""
    aug_type = np.random.choice(['noise', 'shift', 'none'])
    if aug_type == 'noise':
        return add_gaussian_noise(signal, noise_level=0.01)
    if aug_type == 'shift':
        return time_shift(signal, shift_range=0.05)
    return signal


# =============================================================

class OttawaBearingDataset(Dataset):
    HEALTH_CONDITIONS = {
        'H': ('Healthy', 0),
        'I': ('Inner_Race_Fault', 1),
        'O': ('Outer_Race_Fault', 2)
    }
    SPEED_CONDITIONS = ['A', 'B', 'C', 'D']

    def __init__(self,
                 data_path: str,
                 speed_conditions: List[str],
                 shot_per_class: int,
                 sample_len: int = 1024,
                 normalize_type: str = 'mean~std',
                 overlap: float = 0.5,
                 is_train: bool = False):  # 新增 is_train 标志

        self.data_path = Path(data_path)
        self.speed_conditions = speed_conditions
        self.shot_per_class = shot_per_class
        self.sample_len = sample_len
        self.normalize_type = normalize_type
        self.overlap = overlap
        self.is_train = is_train  # 保存标志

        self.class_names = [v[0] for v in self.HEALTH_CONDITIONS.values()]
        self.num_classes = len(self.class_names)

        print(f" Preloading Ottawa data for conditions {self.speed_conditions} (Train mode: {self.is_train})...")
        self.data, self.labels = self._load_and_process_data()

        if self.data is not None and len(self.data) > 0:
            print(f" Preloaded {len(self.data)} Ottawa samples.")
        else:
            logger.warning(f"️ No data loaded for Ottawa conditions {self.speed_conditions}.")

    # (_load_and_process_data, _extract_signal_from_mat, _generate_samples, _finalize_dataset, _select_samples, _normalize_data, __len__ 函数保持不变)
    def _load_and_process_data(self) -> Tuple[np.ndarray, np.ndarray]:
        all_class_samples = [[] for _ in range(self.num_classes)]
        for hc_key, (class_name, label) in self.HEALTH_CONDITIONS.items():
            class_signals = []
            for sc in self.speed_conditions:
                for trial in range(1, 4):
                    file_name = f"{hc_key}-{sc}-{trial}.mat"
                    file_path = self.data_path / file_name
                    if not file_path.exists(): continue
                    signal = self._extract_signal_from_mat(file_path)
                    if signal is not None: class_signals.append(signal)
            if not class_signals: continue
            combined_signal = np.concatenate(class_signals)
            samples = self._generate_samples(combined_signal)
            if samples.shape[0] > 0: all_class_samples[label].append(samples)
        return self._finalize_dataset(all_class_samples)

    def _extract_signal_from_mat(self, file_path: Path) -> np.ndarray:
        try:
            mat_data = sio.loadmat(str(file_path))
            signal = mat_data['Channel_1'].flatten().astype(np.float32)
            return signal
        except Exception as e:
            return None

    def _generate_samples(self, raw_data: np.ndarray) -> np.ndarray:
        if len(raw_data) < self.sample_len: return np.array([])
        step = max(1, int(self.sample_len * (1 - self.overlap)))
        num_samples = (len(raw_data) - self.sample_len) // step + 1
        samples = np.array([raw_data[i * step: i * step + self.sample_len] for i in range(num_samples)])
        return samples.astype(np.float32)

    def _finalize_dataset(self, all_class_samples: List[List[np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
        final_data_list, final_labels_list = [], []
        for label_idx, samples_list in enumerate(all_class_samples):
            if not samples_list: continue
            combined_samples = np.vstack(samples_list)
            selected_samples = self._select_samples(combined_samples)
            final_data_list.append(selected_samples)
            final_labels_list.extend([label_idx] * len(selected_samples))
        if not final_data_list: return np.array([]), np.array([])
        data = np.vstack(final_data_list)
        labels = np.array(final_labels_list, dtype=np.int64)
        return self._normalize_data(data), labels

    def _select_samples(self, samples: np.ndarray) -> np.ndarray:
        num_available = len(samples)
        replace = num_available < self.shot_per_class
        indices = np.random.choice(num_available, self.shot_per_class, replace=replace)
        return samples[indices]

    def _normalize_data(self, data: np.ndarray) -> np.ndarray:
        if self.normalize_type == 'none' or data.size == 0: return data
        if self.normalize_type == 'mean~std':
            mean = np.mean(data, axis=1, keepdims=True)
            std = np.std(data, axis=1, keepdims=True)
            return (data - mean) / (std + 1e-8)
        return data

    def __len__(self) -> int:
        return len(self.data) if self.data is not None else 0

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sample = self.data[idx].copy()  # 使用copy避免修改原始数据
        label = self.labels[idx]

        # ==================== 核心优化点 ====================
        # 如果是训练集，则应用数据增强
        if self.is_train:
            sample = apply_data_augmentation(sample)
        # ====================================================

        sample_tensor = torch.from_numpy(sample).float().unsqueeze(0)
        label_tensor = torch.tensor(label).long()
        return sample_tensor, label_tensor


def create_ottawa_dataloaders(
        data_path: str,
        source_conditions: List[str],
        target_conditions: List[str],
        source_shot: int,
        target_shot: int,
        sample_len: int,
        batch_size: int,
        normalize_type: str,
        num_workers: int
) -> Dict[str, DataLoader]:
    if not Path(data_path).exists():
        raise FileNotFoundError(f"Ottawa data path not found: {data_path}")

    print(" 创建Ottawa数据加载器 (已集成数据增强):")
    print(f"   源域工况: {source_conditions} -> 目标域工况: {target_conditions}")

    # 计算8:2比例的测试集大小
    source_test_shot = int(source_shot * 0.25)  # 源域测试集为训练集的1/4，即总体的20%
    
    datasets = {
        # ==================== 核心优化点 ====================
        # 创建 source_train 数据集时，传入 is_train=True
        'source_train': OttawaBearingDataset(data_path, source_conditions, source_shot, sample_len, normalize_type,
                                             is_train=True),
        # ====================================================
        'source_test': OttawaBearingDataset(data_path, source_conditions, source_test_shot, sample_len, normalize_type,
                                            is_train=False),
        'target': OttawaBearingDataset(data_path, target_conditions, target_shot, sample_len, normalize_type,
                                       is_train=False)
    }

    dataloaders = {}
    for name, ds in datasets.items():
        if len(ds) > 0:
            shuffle = (name == 'source_train')
            dataloaders[name] = DataLoader(
                ds, batch_size=batch_size, shuffle=shuffle, drop_last=shuffle, num_workers=num_workers
            )
            print(f" {name}: {len(ds)} samples")
        else:
            print(f" {name}: 数据加载失败")

    return dataloaders