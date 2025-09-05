# PG_MSAC_Net/datasets/PUT_bearing_dataset.py

"""
PUT轴承数据集处理模块 - 基于Politecnico di Torino数据集
实现跨负载工况的域适应实验配置（D1: 0N负载 ↔ D2: 1800N负载）
参考论文: "Multi-kernel weighted joint domain adaptation network for cross-condition fault diagnosis of rolling bearings"
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import scipy.io as sio
from typing import Tuple, Dict, List
import logging
from pathlib import Path
from sklearn.preprocessing import StandardScaler, MinMaxScaler

logger = logging.getLogger(__name__)


class PUTBearingDataset(Dataset):
    """
    Politecnico di Torino (PUT) 轴承数据集处理类
    支持跨负载工况的域适应实验（D1: 0N ↔ D2: 1800N）
    """
    
    # PUT数据集文件映射 - 基于论文实验设置
    FILE_MAPPINGS = {
        # D1子集 - 负载0N
        'D1': {
            'NS': ['C0A_100_000_1.mat', 'C0A_200_000_1.mat', 'C0A_300_000_1.mat', 'C0A_400_000_1.mat', 'C0A_500_000_1.mat'],
            'IF': ['C1A_100_000_2.mat', 'C1A_200_000_2.mat', 'C1A_300_000_2.mat', 'C1A_400_000_2.mat', 'C1A_500_000_2.mat'],
            'RF': ['C4A_100_000_1.mat', 'C4A_200_000_1.mat', 'C4A_300_000_1.mat', 'C4A_400_000_1.mat', 'C4A_500_000_1.mat']
        },
        # D2子集 - 负载1800N  
        'D2': {
            'NS': ['C0A_100_899_1.mat', 'C0A_200_899_1.mat', 'C0A_300_899_1.mat'],
            'IF': ['C1A_100_898_2.mat', 'C1A_200_898_2.mat', 'C1A_300_898_2.mat'],
            'RF': ['C4A_100_895_1.mat', 'C4A_200_895_1.mat', 'C4A_300_895_1.mat']
        }
    }
    
    CLASS_MAP = {'NS': 0, 'IF': 1, 'RF': 2}
    
    def __init__(self,
                 data_path: str,
                 subset_name: str,  # 'D1' or 'D2'
                 shot_per_class: int,
                 sample_len: int = 1024,
                 normalize_type: str = 'mean~std',
                 overlap: float = 0.5,
                 mode: str = 'train'):
        
        self.data_path = Path(data_path)
        self.subset_name = subset_name
        self.shot_per_class = shot_per_class
        self.sample_len = sample_len
        self.normalize_type = normalize_type
        self.overlap = overlap
        self.mode = mode
        
        self.class_names = list(self.CLASS_MAP.keys())
        self.num_classes = len(self.class_names)
        
        print(f"初始化PUT数据集 - 子集{subset_name} ({mode}模式)")
        print(f"   路径: {data_path}")
        print(f"   样本长度: {sample_len}, 每类样本数: {shot_per_class}")
        
        # 加载和处理数据
        self.data, self.labels = self._load_and_process_data()
        
        if self.data is not None and len(self.data) > 0:
            print(f"PUT-{subset_name}数据加载完成: {len(self.data)} 个样本")
            self._print_class_distribution()
        else:
            raise RuntimeError(f"PUT-{subset_name}数据加载失败!")
    
    def _print_class_distribution(self):
        """打印类别分布"""
        unique, counts = np.unique(self.labels, return_counts=True)
        print("   类别分布:")
        for cls_idx, count in zip(unique, counts):
            cls_name = self.class_names[cls_idx]
            print(f"     {cls_name}: {count} 个样本")
    
    def _load_and_process_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """加载和处理PUT数据"""
        all_data = []
        all_labels = []
        
        file_mapping = self.FILE_MAPPINGS[self.subset_name]
        
        for fault_type, file_list in file_mapping.items():
            label = self.CLASS_MAP[fault_type]
            
            for file_name in file_list:
                file_path = self.data_path / file_name
                
                if not file_path.exists():
                    logger.warning(f"文件不存在: {file_path}")
                    continue
                
                # 加载.mat文件
                try:
                    mat_data = sio.loadmat(str(file_path))
                    # 获取信号数据 - PUT数据集通常包含6个通道
                    signal_data = None
                    for key in mat_data.keys():
                        if not key.startswith('__') and isinstance(mat_data[key], np.ndarray):
                            if mat_data[key].ndim == 2 and mat_data[key].shape[1] == 6:
                                signal_data = mat_data[key]
                                break
                    
                    if signal_data is None:
                        logger.warning(f"未找到有效信号数据: {file_name}")
                        continue
                    
                    # 使用第一个通道的数据 (通常是轴向振动)
                    signal = signal_data[:, 0]  
                    
                    # 分割样本
                    samples = self._split_signal(signal)
                    if len(samples) > 0:
                        # 限制每个文件的样本数量
                        max_samples = min(len(samples), self.shot_per_class // len(file_list))
                        selected_samples = samples[:max_samples]
                        
                        all_data.extend(selected_samples)
                        all_labels.extend([label] * len(selected_samples))
                        
                        print(f"     {fault_type}-{file_name}: 提取 {len(selected_samples)} 个样本")
                    
                except Exception as e:
                    logger.error(f"加载文件失败 {file_name}: {e}")
                    continue
        
        if len(all_data) == 0:
            return None, None
        
        # 转换为numpy数组
        data = np.array(all_data)
        labels = np.array(all_labels)
        
        # 数据标准化
        if self.normalize_type == 'mean~std':
            data = self._standardize_data(data)
        elif self.normalize_type == 'min~max':
            data = self._minmax_normalize_data(data)
        
        return data, labels
    
    def _split_signal(self, signal: np.ndarray) -> List[np.ndarray]:
        """将信号分割成固定长度的样本"""
        if len(signal) < self.sample_len:
            return []
        
        samples = []
        step = int(self.sample_len * (1 - self.overlap))
        
        for i in range(0, len(signal) - self.sample_len + 1, step):
            sample = signal[i:i + self.sample_len]
            samples.append(sample.reshape(1, -1))  # [1, sample_len]
        
        return samples
    
    def _standardize_data(self, data: np.ndarray) -> np.ndarray:
        """标准化数据 (均值=0, 标准差=1)"""
        data_flat = data.reshape(len(data), -1)
        scaler = StandardScaler()
        data_normalized = scaler.fit_transform(data_flat)
        return data_normalized.reshape(data.shape)
    
    def _minmax_normalize_data(self, data: np.ndarray) -> np.ndarray:
        """最小最大值归一化"""
        data_flat = data.reshape(len(data), -1)
        scaler = MinMaxScaler()
        data_normalized = scaler.fit_transform(data_flat)
        return data_normalized.reshape(data.shape)
    
    def __len__(self):
        return len(self.data) if self.data is not None else 0
    
    def __getitem__(self, idx):
        if self.data is None:
            raise IndexError("数据未加载")
        
        signal = torch.FloatTensor(self.data[idx])
        label = torch.LongTensor([self.labels[idx]])[0]
        
        return signal, label


def create_put_dataloaders(data_path: str,
                          source_subset: str,  # 'D1' or 'D2' 
                          target_subset: str,  # 'D1' or 'D2'
                          source_shot: int,
                          target_shot: int,
                          sample_len: int = 1024,
                          batch_size: int = 64,
                          num_workers: int = 0,
                          normalize_type: str = 'mean~std',
                          **kwargs) -> Dict[str, DataLoader]:
    """
    创建PUT数据集的数据加载器
    
    Args:
        data_path: PUT数据集路径
        source_subset: 源域子集 ('D1': 0N负载, 'D2': 1800N负载)  
        target_subset: 目标域子集 ('D1': 0N负载, 'D2': 1800N负载)
        source_shot: 源域每类样本数
        target_shot: 目标域每类样本数
        sample_len: 样本长度
        batch_size: 批大小
        num_workers: 数据加载进程数
        normalize_type: 标准化方式
    
    Returns:
        包含训练和测试数据加载器的字典
    """
    
    print(f"\n创建PUT数据加载器:")
    print(f"   跨域任务: {source_subset} → {target_subset}")
    print(f"   源域样本: {source_shot}/类, 目标域样本: {target_shot}/类")
    
    try:
        # 创建源域数据集
        source_dataset = PUTBearingDataset(
            data_path=data_path,
            subset_name=source_subset,
            shot_per_class=source_shot,
            sample_len=sample_len,
            normalize_type=normalize_type,
            mode='source'
        )
        
        # 创建目标域数据集  
        target_dataset = PUTBearingDataset(
            data_path=data_path,
            subset_name=target_subset,
            shot_per_class=target_shot,
            sample_len=sample_len,
            normalize_type=normalize_type,
            mode='target'
        )
        
        # 源域数据分割 (80% 训练, 20% 测试)
        source_size = len(source_dataset)
        train_size = int(0.8 * source_size)
        test_size = source_size - train_size
        
        source_train_dataset, source_test_dataset = torch.utils.data.random_split(
            source_dataset, [train_size, test_size],
            generator=torch.Generator().manual_seed(42)
        )
        
        # 创建数据加载器
        source_train_loader = DataLoader(
            source_train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            drop_last=True
        )
        
        source_test_loader = DataLoader(
            source_test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            drop_last=False
        )
        
        target_loader = DataLoader(
            target_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            drop_last=True
        )
        
        dataloaders = {
            'source_train': source_train_loader,
            'source_test': source_test_loader,
            'target': target_loader
        }
        
        print(f"PUT数据加载器创建成功!")
        print(f"   源域训练: {len(source_train_loader.dataset)} 样本")
        print(f"   源域测试: {len(source_test_loader.dataset)} 样本") 
        print(f"   目标域: {len(target_loader.dataset)} 样本")
        
        return dataloaders
        
    except Exception as e:
        logger.error(f"PUT数据加载器创建失败: {e}")
        import traceback
        traceback.print_exc()
        return {}


if __name__ == "__main__":
    # 测试代码
    data_path = r"C:\Users\33075\Desktop\Paper_1\PG_MSAC_Net\data\PUT"
    
    # 测试D1→D2跨域任务
    dataloaders = create_put_dataloaders(
        data_path=data_path,
        source_subset='D1',  # 0N负载
        target_subset='D2',  # 1800N负载  
        source_shot=200,
        target_shot=200,
        sample_len=1024,
        batch_size=32
    )
    
    if dataloaders:
        print(f"\n数据加载器测试:")
        for name, loader in dataloaders.items():
            if len(loader) > 0:
                batch_data, batch_labels = next(iter(loader))
                print(f"   {name}: {batch_data.shape}, {batch_labels.shape}")