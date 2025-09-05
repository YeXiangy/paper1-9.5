# PG_MSAC_Net/datasets/CWRU_bearing_dataset.py

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import scipy.io as sio
from typing import Tuple, Dict, List
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class CWRUBearingDataset(Dataset):
    """
    Case Western Reserve University (CWRU) 轴承数据集处理模块 - 【路径修复版】。
    该模块参考了 DPICEN 项目中的数据处理方式，并适配于 PG_MSAC_Net 框架。
    支持跨负载 (cross-load) 的域适应实验配置。
    """

    # 根据说明文件和 DPICEN/datasets/CWRU.py 构建文件名到工况的映射。
    # 格式: '文件名': ('故障类型', '故障直径_inch', '负载_hp')
    FILE_MAPPINGS = {
        # 正常数据 (Normal Baseline Data)
        '97': ('Normal', '0', '0'), '98': ('Normal', '0', '1'),
        '99': ('Normal', '0', '2'), '100': ('Normal', '0', '3'),
        # 驱动端 (DE) 12k 故障数据
        '105': ('Inner_Race', '0.007', '0'), '118': ('Ball', '0.007', '0'), '130': ('Outer_Race', '0.007', '0'),
        '106': ('Inner_Race', '0.007', '1'), '119': ('Ball', '0.007', '1'), '131': ('Outer_Race', '0.007', '1'),
        '107': ('Inner_Race', '0.007', '2'), '120': ('Ball', '0.007', '2'), '132': ('Outer_Race', '0.007', '2'),
        '108': ('Inner_Race', '0.007', '3'), '121': ('Ball', '0.007', '3'), '133': ('Outer_Race', '0.007', '3'),
        '169': ('Inner_Race', '0.014', '0'), '185': ('Ball', '0.014', '0'), '197': ('Outer_Race', '0.014', '0'),
        '170': ('Inner_Race', '0.014', '1'), '186': ('Ball', '0.014', '1'), '198': ('Outer_Race', '0.014', '1'),
        '171': ('Inner_Race', '0.014', '2'), '187': ('Ball', '0.014', '2'), '199': ('Outer_Race', '0.014', '2'),
        '172': ('Inner_Race', '0.014', '3'), '188': ('Ball', '0.014', '3'), '200': ('Outer_Race', '0.014', '3'),
        '209': ('Inner_Race', '0.021', '0'), '222': ('Ball', '0.021', '0'), '234': ('Outer_Race', '0.021', '0'),
        '210': ('Inner_Race', '0.021', '1'), '223': ('Ball', '0.021', '1'), '235': ('Outer_Race', '0.021', '1'),
        '211': ('Inner_Race', '0.021', '2'), '224': ('Ball', '0.021', '2'), '236': ('Outer_Race', '0.021', '2'),
        '212': ('Inner_Race', '0.021', '3'), '225': ('Ball', '0.021', '3'), '237': ('Outer_Race', '0.021', '3'),
    }

    CLASS_MAP = {'Normal': 0, 'Inner_Race': 1, 'Ball': 2, 'Outer_Race': 3}

    def __init__(self,
                 data_path: str,
                 motor_loads: List[str],
                 shot_per_class: int,
                 sample_len: int = 1024,
                 normalize_type: str = 'mean~std',
                 overlap: float = 0.5,
                 data_type: str = 'DE'):

        self.data_path = Path(data_path)
        self.motor_loads = motor_loads
        self.shot_per_class = shot_per_class
        self.sample_len = sample_len
        self.normalize_type = normalize_type
        self.overlap = overlap
        self.data_type_prefix = f'{data_type}_time'

        self.class_names = list(self.CLASS_MAP.keys())
        self.num_classes = len(self.class_names)

        print(f" Preloading CWRU data for loads {self.motor_loads} HP...")
        self.data, self.labels = self._load_and_process_data()

        if self.data is not None and len(self.data) > 0:
            print(f" Preloaded {len(self.data)} samples.")
        else:
            logger.warning(f"️ No data loaded for CWRU loads {self.motor_loads}.")

    def _load_and_process_data(self) -> Tuple[np.ndarray, np.ndarray]:
        all_class_samples = [[] for _ in range(self.num_classes)]

        relevant_files = {
            k: v for k, v in self.FILE_MAPPINGS.items() if v[2] in self.motor_loads
        }

        for file_num, (fault_type, _, _) in relevant_files.items():
            label = self.CLASS_MAP[fault_type]

            # ==================== 核心修正点 ====================
            # 根据文件名判断其所在的子文件夹
            if fault_type == 'Normal':
                subfolder = 'Normal Baseline Data'
            else:
                # 假设所有故障数据都在 '12k Drive End Bearing Fault Data' 中
                # 如果您要使用48k数据，需要在这里添加更复杂的逻辑
                subfolder = '12k Drive End Bearing Fault Data'

            file_path = self.data_path / subfolder / f"{file_num}.mat"
            # ====================================================

            if not file_path.exists():
                logger.warning(f"File not found: {file_path}")
                continue

            signal = self._extract_signal_from_mat(file_path)
            if signal is not None:
                samples = self._generate_samples(signal)
                if samples.shape[0] > 0:
                    all_class_samples[label].append(samples)

        return self._finalize_dataset(all_class_samples)

    def _extract_signal_from_mat(self, file_path: Path) -> np.ndarray:
        try:
            mat_contents = sio.loadmat(file_path)
            data_key = [k for k in mat_contents.keys() if self.data_type_prefix in k][0]
            signal = mat_contents[data_key].flatten().astype(np.float32)
            return signal
        except Exception as e:
            logger.error(f"Error reading file {file_path}: {e}")
            return None

    def _generate_samples(self, raw_data: np.ndarray) -> np.ndarray:
        if len(raw_data) < self.sample_len:
            return np.array([])
        step = max(1, int(self.sample_len * (1 - self.overlap)))
        num_samples = (len(raw_data) - self.sample_len) // step + 1
        samples = np.array([
            raw_data[i * step: i * step + self.sample_len]
            for i in range(num_samples)
        ])
        return samples.astype(np.float32)

    def _finalize_dataset(self, all_class_samples: List[List[np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
        final_data_list, final_labels_list = [], []

        for label_idx, samples_list in enumerate(all_class_samples):
            if not samples_list:
                class_name = self.class_names[label_idx]
                logger.warning(f"No samples for class {class_name} (index {label_idx})")
                continue

            combined_samples = np.vstack(samples_list)
            selected_samples = self._select_samples(combined_samples)

            final_data_list.append(selected_samples)
            final_labels_list.extend([label_idx] * len(selected_samples))

        if not final_data_list:
            return np.array([]), np.array([])

        data = np.vstack(final_data_list)
        labels = np.array(final_labels_list, dtype=np.int64)

        return self._normalize_data(data), labels

    def _select_samples(self, samples: np.ndarray) -> np.ndarray:
        num_available = len(samples)
        replace = num_available < self.shot_per_class
        indices = np.random.choice(num_available, self.shot_per_class, replace=replace)
        return samples[indices]

    def _normalize_data(self, data: np.ndarray) -> np.ndarray:
        if self.normalize_type == 'none' or data.size == 0:
            return data
        if self.normalize_type == 'mean~std':
            mean = np.mean(data, axis=1, keepdims=True)
            std = np.std(data, axis=1, keepdims=True)
            return (data - mean) / (std + 1e-8)
        return data

    def __len__(self) -> int:
        return len(self.data) if self.data is not None else 0

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sample_tensor = torch.from_numpy(self.data[idx]).float().unsqueeze(0)
        label_tensor = torch.tensor(self.labels[idx]).long()
        return sample_tensor, label_tensor


def create_cwru_dataloaders(
        data_path: str,
        source_loads: List[str],
        target_loads: List[str],
        source_shot: int,
        target_shot: int,
        sample_len: int,
        batch_size: int,
        normalize_type: str,
        num_workers: int
) -> Dict[str, DataLoader]:
    if not Path(data_path).exists():
        raise FileNotFoundError(f"CWRU data path not found: {data_path}")

    print(" 创建CWRU数据加载器:")
    print(f"   源域负载: {source_loads} hp -> 目标域负载: {target_loads} hp")

    # 计算8:2比例的测试集大小
    source_test_shot = int(source_shot * 0.25)  # 源域测试集为训练集的1/4，即总体的20%
    
    datasets = {
        'source_train': CWRUBearingDataset(data_path, source_loads, source_shot, sample_len, normalize_type),
        'source_test': CWRUBearingDataset(data_path, source_loads, source_test_shot, sample_len, normalize_type),
        'target': CWRUBearingDataset(data_path, target_loads, target_shot, sample_len, normalize_type)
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