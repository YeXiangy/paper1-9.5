# PG_MSAC_Net/datasets/__init__.py

"""
Datasets module for PG-MSAC-Net - [最终集成版]
"""

from .JNU_bearing_dataset import JNUBearingDataset, create_jnu_dataloaders
from .SEU_bearing_dataset import SEUBearingDataset, create_seu_dataloaders
from .PU_bearing_dataset import PUBearingDataset, create_pu_dataloaders
from .CWRU_bearing_dataset import CWRUBearingDataset, create_cwru_dataloaders
from .ottawa_bearing_dataset import OttawaBearingDataset, create_ottawa_dataloaders # 修正导入
from .PUT_bearing_dataset import PUTBearingDataset, create_put_dataloaders


__all__ = [
    'JNUBearingDataset',
    'create_jnu_dataloaders',
    'SEUBearingDataset',
    'create_seu_dataloaders',
    'PUBearingDataset',
    'create_pu_dataloaders',
    'CWRUBearingDataset',
    'create_cwru_dataloaders',
    'OttawaBearingDataset',
    'create_ottawa_dataloaders', # 修正导出
    'PUTBearingDataset',
    'create_put_dataloaders',
]

# 数据集信息注册表
DATASET_INFO = {
    'JNU_bearing': {
        'dataset_class': JNUBearingDataset,
        'dataloader_function': create_jnu_dataloaders,
        'num_classes': 4,
        'class_names': ['Normal', 'tb', 'ib', 'ob'],
        'description': 'JNU bearing dataset for cross-speed experiments'
    },
    'SEU_bearing': {
        'dataset_class': SEUBearingDataset,
        'dataloader_function': create_seu_dataloaders,
        'num_classes': 5,
        'class_names': ['health', 'ball', 'inner', 'outer', 'comb'],
        'description': 'SEU bearing dataset for cross-condition experiments'
    },
    'PU_bearing': {
        'dataset_class': PUBearingDataset,
        'dataloader_function': create_pu_dataloaders,
        'num_classes': 4,
        'class_names': ['Healthy', 'Outer_Race_Fault', 'Inner_Race_Fault', 'Compound_Fault'],
        'description': 'Paderborn University bearing dataset for cross-condition experiments'
    },
    'CWRU_bearing': {
        'dataset_class': CWRUBearingDataset,
        'dataloader_function': create_cwru_dataloaders,
        'num_classes': 4,
        'class_names': ['Normal', 'Inner_Race', 'Ball', 'Outer_Race'],
        'description': 'CWRU bearing dataset for cross-load experiments'
    },
    'Ottawa_bearing': {
        'dataset_class': OttawaBearingDataset,
        'dataloader_function': create_ottawa_dataloaders, # 修正函数名
        'num_classes': 3,
        'class_names': ['Healthy', 'Inner_Race_Fault', 'Outer_Race_Fault'],
        'description': 'Ottawa bearing dataset for time-varying speed conditions'
    },
    'PUT_bearing': {
        'dataset_class': PUTBearingDataset,
        'dataloader_function': create_put_dataloaders,
        'num_classes': 3,
        'class_names': ['NS', 'IF', 'RF'],
        'description': 'PUT bearing dataset for cross-load experiments (0N vs 1800N)'
    }
}


def get_dataset_info(dataset_name: str):
    """获取数据集信息"""
    return DATASET_INFO.get(dataset_name, None)


def list_available_datasets():
    """列出可用的数据集"""
    return list(DATASET_INFO.keys())