"""
Paderborn University (PU) 轴承数据集处理模块 - 灵活工况配置版本
支持更多工况组合的跨域测试
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import scipy.io as sio
from typing import Tuple, Dict, List
import warnings
import logging
from pathlib import Path

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)


def add_gaussian_noise(signal: np.ndarray, noise_level: float = 0.02) -> np.ndarray:
    """添加高斯噪声进行数据增强"""
    noise = np.random.normal(0, noise_level, signal.shape)
    return signal + noise


def time_shift(signal: np.ndarray, shift_range: float = 0.1) -> np.ndarray:
    """时间偏移数据增强"""
    shift = int(len(signal) * shift_range * (np.random.random() - 0.5))
    return np.roll(signal, shift)


def amplitude_scaling(signal: np.ndarray, scale_range: tuple = (0.8, 1.2)) -> np.ndarray:
    """幅值缩放数据增强"""
    scale = np.random.uniform(scale_range[0], scale_range[1])
    return signal * scale


def apply_data_augmentation(signal: np.ndarray, augment_prob: float = 0.5) -> np.ndarray:
    """随机应用数据增强"""
    if np.random.random() < augment_prob:
        # 随机选择一种增强方式
        aug_type = np.random.choice(['noise', 'shift', 'scale'])

        if aug_type == 'noise':
            signal = add_gaussian_noise(signal, noise_level=0.01)
        elif aug_type == 'shift':
            signal = time_shift(signal, shift_range=0.05)
        elif aug_type == 'scale':
            signal = amplitude_scaling(signal, scale_range=(0.9, 1.1))

    return signal


class PUBearingDataset(Dataset):
    """Paderborn University (PU) 轴承数据集类 - 灵活工况配置版本"""

    #  扩展的工况映射，支持更多工况组合
    CONDITION_MAPPINGS = {
        # 转速变化 (N: Normal speed - 15=1500rpm, 09=900rpm)
        'N15_M07_F10': {'description': '1500rpm_0.7Nm_1000N', 'type': 'baseline'},
        'N09_M07_F10': {'description': '900rpm_0.7Nm_1000N', 'type': 'speed_change'},

        # 扭矩变化 (M: Moment/Torque - 07=0.7Nm, 01=0.1Nm)
        'N15_M01_F10': {'description': '1500rpm_0.1Nm_1000N', 'type': 'torque_change'},

        # 径向力变化 (F: Force - 10=1000N, 04=400N)
        'N15_M07_F04': {'description': '1500rpm_0.7Nm_400N', 'type': 'force_change'},

        # 可以根据实际数据添加更多工况
        # 'N12_M05_F08': {'description': '1200rpm_0.5Nm_800N', 'type': 'mixed_change'},
    }

    # 类级别常量，避免重复定义
    CLASS_MAP = {
        'Healthy': (0, ['K001', 'K002', 'K003']),
        'Outer_Race_Fault': (1, ['KA01', 'KA07', 'KA15']),
        'Inner_Race_Fault': (2, ['KI01', 'KI04', 'KI16']),
        'Compound_Fault': (3, ['KB23', 'KB24', 'KB27'])
    }

    # 数据类型索引映射
    DATA_TYPE_INDEX = {'current': 5, 'vibration': 6}

    def __init__(self,
                 data_path: str,
                 condition_code: str,
                 shot_per_class: int,
                 sample_len: int = 2048,
                 normalize_type: str = 'mean~std',
                 overlap: float = 0.5,
                 data_type: str = 'current',
                 enable_augmentation: bool = True,
                 augment_prob: float = 0.3):

        self.enable_augmentation = enable_augmentation
        self.augment_prob = augment_prob

        # 参数初始化
        self.data_path = Path(data_path)
        self.condition_code = condition_code
        self.shot_per_class = shot_per_class
        self.sample_len = sample_len
        self.normalize_type = normalize_type
        self.overlap = overlap
        self.data_type = data_type

        # 验证工况代码
        if condition_code not in self.CONDITION_MAPPINGS:
            available_conditions = list(self.CONDITION_MAPPINGS.keys())
            raise ValueError(f"未知的工况代码: {condition_code}. 可用工况: {available_conditions}")

        # 类别信息
        self.class_names = list(self.CLASS_MAP.keys())
        self.num_classes = len(self.class_names)

        print(f" Preloading PU data for condition '{self.condition_code}'...")
        print(f"   工况描述: {self.CONDITION_MAPPINGS[condition_code]['description']}")
        print(f"   工况类型: {self.CONDITION_MAPPINGS[condition_code]['type']}")
        print(f"   故障类别: {self.class_names}")
        print(f"   数据增强: {'启用' if enable_augmentation else '禁用'}")

        # 验证文件存在性
        self._verify_files_exist()

        self.data, self.labels = self._load_and_process_data()

        if self.data is not None and len(self.data) > 0:
            print(f" Preloaded {len(self.data)} samples.")
        else:
            logger.warning(f"️ No data loaded for PU condition '{self.condition_code}'.")

    def _verify_files_exist(self):
        """验证所有需要的文件是否存在"""
        print(f" 验证PU文件存在性 ({self.condition_code}):")
        missing_folders = []

        for class_name, (label, bearing_folders) in self.CLASS_MAP.items():
            print(f"   {class_name}:")
            for bearing_folder in bearing_folders:
                bearing_path = self.data_path / bearing_folder
                if bearing_path.is_dir():
                    # 检查是否有对应工况的文件
                    target_files = list(bearing_path.glob(f'{self.condition_code}*.mat'))
                    if target_files:
                        print(f"      {bearing_folder}: {len(target_files)} 个文件")
                    else:
                        print(f"     ️ {bearing_folder}: 文件夹存在但无 {self.condition_code} 文件")
                        missing_folders.append(f"{bearing_folder} -> 无{self.condition_code}文件")
                else:
                    print(f"      {bearing_folder}: 文件夹不存在")
                    missing_folders.append(f"{bearing_folder} -> 文件夹不存在")

        if missing_folders:
            print(f"\n️ 发现缺失项目:")
            for missing in missing_folders:
                print(f"     - {missing}")
            print(f"   数据路径: {self.data_path}")

    def _load_and_process_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """加载和处理数据的主要流程"""
        all_class_samples = [[] for _ in range(self.num_classes)]

        for class_name, (label, bearing_folders) in self.CLASS_MAP.items():
            print(f"    处理 {class_name}...")
            class_signals = self._load_class_signals(bearing_folders)
            if class_signals:
                samples = self._process_class_signals(class_signals)
                if samples.shape[0] > 0:
                    all_class_samples[label].append(samples)
                    print(f"    {class_name}: 生成 {samples.shape[0]} 个样本")
                else:
                    print(f"    {class_name}: 样本生成失败")
            else:
                print(f"    {class_name}: 信号加载失败")

        return self._finalize_dataset(all_class_samples)

    def _load_class_signals(self, bearing_folders: List[str]) -> List[np.ndarray]:
        """加载单个类别的所有信号"""
        class_signals = []

        for bearing_folder in bearing_folders:
            bearing_path = self.data_path / bearing_folder
            if not bearing_path.is_dir():
                logger.warning(f"Directory not found: {bearing_folder}")
                continue

            target_files = list(bearing_path.glob(f'{self.condition_code}*.mat'))
            if not target_files:
                logger.warning(f"No files found for {bearing_folder} with condition {self.condition_code}")
                continue

            for file_path in target_files:
                signal = self._extract_signal_from_mat(file_path)
                if signal is not None:
                    class_signals.append(signal)

        return class_signals

    def _extract_signal_from_mat(self, file_path: Path) -> np.ndarray:
        """从MAT文件中提取信号"""
        try:
            mat_contents = sio.loadmat(file_path, squeeze_me=True, struct_as_record=False)
            data_key = [k for k in mat_contents.keys() if not k.startswith('__')][0]
            data_struct = mat_contents[data_key]

            # 根据数据类型选择信号索引
            signal_index = self.DATA_TYPE_INDEX[self.data_type]
            signal_struct = data_struct.Y[signal_index]

            return signal_struct.Data.flatten().astype(np.float32)

        except Exception as e:
            logger.error(f"Error reading file {file_path}: {e}")
            return None

    def _process_class_signals(self, class_signals: List[np.ndarray]) -> np.ndarray:
        """处理单个类别的信号列表"""
        if not class_signals:
            return np.array([])

        combined_signal = np.concatenate(class_signals).astype(np.float32)
        return self._generate_samples(combined_signal)

    def _generate_samples(self, raw_data: np.ndarray) -> np.ndarray:
        """生成固定长度样本"""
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
        """最终化数据集"""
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
        """选择指定数量的样本"""
        num_available = len(samples)
        replace = num_available < self.shot_per_class
        indices = np.random.choice(num_available, self.shot_per_class, replace=replace)

        if replace:
            print(f"     重复采样: {num_available} -> {self.shot_per_class}")
        else:
            print(f"     随机采样: {num_available} -> {self.shot_per_class}")

        return samples[indices]

    def _normalize_data(self, data: np.ndarray) -> np.ndarray:
        """数据标准化"""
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
        sample = self.data[idx].copy()  # 复制以避免修改原始数据
        label = self.labels[idx]

        # 在这里应用数据增强
        if self.enable_augmentation and np.random.random() < self.augment_prob:
            sample = apply_data_augmentation(sample, augment_prob=1.0)  # 强制应用

        sample_tensor = torch.from_numpy(sample).float().unsqueeze(0)
        label_tensor = torch.tensor(label).long()
        return sample_tensor, label_tensor


def create_pu_dataloaders(
        data_path: str,
        source_condition: str,
        target_condition: str,
        source_shot: int,
        target_shot: int,
        sample_len: int,
        batch_size: int,
        normalize_type: str,
        num_workers: int,
        enable_augmentation: bool = True,
        augment_prob: float = 0.3
) -> Dict[str, DataLoader]:
    """创建PU数据加载器 - 灵活工况配置版本"""

    if not Path(data_path).exists():
        raise FileNotFoundError(f"PU data path not found: {data_path}")

    print(f" 创建PU数据加载器:")
    print(f"   源域: {source_condition} -> 目标域: {target_condition}")

    # 验证工况代码
    available_conditions = list(PUBearingDataset.CONDITION_MAPPINGS.keys())
    if source_condition not in available_conditions:
        raise ValueError(f"未知的源域工况: {source_condition}. 可用: {available_conditions}")
    if target_condition not in available_conditions:
        raise ValueError(f"未知的目标域工况: {target_condition}. 可用: {available_conditions}")

    print(f"   源域描述: {PUBearingDataset.CONDITION_MAPPINGS[source_condition]['description']}")
    print(f"   目标域描述: {PUBearingDataset.CONDITION_MAPPINGS[target_condition]['description']}")
    print(f"   样本长度: {sample_len}")
    print(f"   源域每类样本: {source_shot}, 目标域每类样本: {target_shot}")

    # 通用DataLoader配置
    pin_memory = torch.cuda.is_available()
    dataloader_kwargs = {'num_workers': num_workers, 'pin_memory': pin_memory}
    if num_workers > 0:
        dataloader_kwargs.update({'prefetch_factor': 2, 'persistent_workers': True})

    # 修改数据集配置，只对训练集启用数据增强
    datasets = {}

    # 源域训练集 - 启用数据增强
    print(f"\n 创建源域训练集 ({source_condition})...")
    datasets['source_train'] = PUBearingDataset(
        data_path, source_condition, source_shot, sample_len, normalize_type,
        enable_augmentation=enable_augmentation, augment_prob=augment_prob
    )

    # 计算8:2比例的测试集大小
    source_test_shot = int(source_shot * 0.25)  # 源域测试集为训练集的1/4，即总体的20%
    
    # 源域测试集 - 不启用数据增强
    print(f"\n 创建源域测试集 ({source_condition})...")
    datasets['source_test'] = PUBearingDataset(
        data_path, source_condition, source_test_shot, sample_len, normalize_type,
        enable_augmentation=False
    )

    # 目标域 - 不启用数据增强
    print(f"\n 创建目标域集 ({target_condition})...")
    datasets['target'] = PUBearingDataset(
        data_path, target_condition, target_shot, sample_len, normalize_type,
        enable_augmentation=False
    )

    # 验证数据集
    valid_datasets = {}
    for name, dataset in datasets.items():
        if len(dataset) > 0:
            valid_datasets[name] = dataset
            print(f" {name}: {len(dataset)} samples")

            # 验证类别分布
            if dataset.labels is not None:
                unique_labels, counts = np.unique(dataset.labels, return_counts=True)
                class_dist = {}
                for label, count in zip(unique_labels, counts):
                    class_name = dataset.class_names[label] if label < len(dataset.class_names) else f"Unknown_{label}"
                    class_dist[class_name] = count
                print(f"   类别分布: {class_dist}")
        else:
            print(f" {name}: 数据加载失败")

    if len(valid_datasets) < 3:
        available = list(valid_datasets.keys())
        missing = set(['source_train', 'source_test', 'target']) - set(available)
        raise ValueError(f"PU数据集不完整。成功: {available}, 失败: {list(missing)}")

    dataloaders = {}
    for name, dataset in valid_datasets.items():
        shuffle = (name == 'source_train')
        dataloaders[name] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            drop_last=shuffle,
            **dataloader_kwargs
        )

    print(f" 所有PU数据加载器创建成功")
    return dataloaders