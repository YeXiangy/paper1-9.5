# PG-MSAC-Net 项目结构

## 📁 核心模块
```
models/
├── PG_MSAC_Net.py      # 主模型
├── MPIE.py             # 物理不变特征编码器
├── AMSCNN.py           # 自适应多尺度CNN
├── MSGDA.py            # 多尺度梯度域适应
└── MSR.py              # 多层稀疏正则化

training/
├── trainer.py                    # 三阶段渐进式训练器
├── simplified_loss_functions.py  # 简化的损失函数（Focal+Domain+Separation）
└── seu_optimizer.py             # SEU数据集专用优化器

evaluation/
├── evaluator.py          # 统一评估模块
└── enhanced_evaluator.py # 增强评估（F1、Precision、Recall等）

datasets/
├── JNU_bearing_dataset.py    # JNU数据加载器
├── SEU_gearbox_dataset.py    # SEU数据加载器
├── PU_bearing_dataset.py     # PU数据加载器
├── CWRU_dataset.py           # CWRU数据加载器
├── Ottawa_dataset.py         # Ottawa数据加载器
└── PUT_dataset.py            # PUT数据加载器

utils/
├── universal_visualization.py  # 统一可视化模块
└── enhanced_visualization.py   # 增强可视化（ROC、雷达图等）

config/
├── experiment_configs.py  # 实验配置（数据集参数、任务定义）
└── model_config.py       # 模型配置（MPIE、AMSCNN、MSGDA参数）
```

## 🚀 主程序
```
main.py                # 主训练脚本
```

## 📊 实验结果
```
results/
└── visualizations/    # 可视化结果
    └── [实验名称_时间戳]/
        ├── 收敛曲线.png
        ├── 混淆矩阵_Source.png
        ├── 混淆矩阵_Target.png
        ├── 聚类图_UMAP.png
        ├── 跨域结果分析.png
        ├── roc_curves.png
        ├── performance_radar.png
        └── feature_importance_detailed.png
```

## 🗂️ 存档文件
```
archive/
├── verify_optimal_loss.py  # 损失函数验证脚本（已完成使命）
└── ablation_study.py       # 消融实验脚本（已完成使命）
```

## 🔧 配置说明

### 数据集配置
- CWRU: patience=15, epochs=30（标准基准）
- JNU: patience=30, epochs=50（变速挑战）
- SEU: patience=40, epochs=60（齿轮箱复杂）
- PU: patience=50, epochs=70（真实损伤）
- Ottawa: patience=60, epochs=80（最复杂）
- PUT: patience=25, epochs=80（跨负载）

### 损失函数
- **Focal Loss**: 处理类别不平衡（γ=2.5）
- **Domain Loss**: 域适应（λ=0.3）
- **Separation Loss**: 类别分离（λ=0.2）

### 模型组件
- **MPIE**: 23维物理不变特征
- **AMSCNN**: [3,7,15]多尺度卷积核
- **MSGDA**: KurtosisMMD域适应
- **MSR**: 残差连接稀疏正则化

## 📝 使用方法
```python
# 运行CWRU实验
python main.py  # EXPERIMENT_TASK = 'CWRU_0HP_TO_3HP'

# 切换数据集
# 编辑main.py第120行
EXPERIMENT_TASK = 'JNU_800_TO_600'  # 改为JNU实验
```

## 🎯 代码特点
1. **模块化设计**: 各组件独立，易于维护
2. **配置集中管理**: 所有参数在config/目录
3. **简化损失函数**: 只保留验证有效的3个组件
4. **清晰的命名**: 统一使用描述性命名
5. **完整的可视化**: 学术论文级别的图表输出