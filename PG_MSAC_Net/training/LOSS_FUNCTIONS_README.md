# 损失函数模块说明

## 当前使用的损失函数

### `simplified_loss_functions.py` ✅ (推荐使用)
- **OptimalLossCombination**: 基于消融实验验证的最优组合
  - Focal Loss (γ=2.5): 处理类别不平衡
  - Domain Loss (λ=0.3): 域适应
  - Separation Loss (λ=0.2): 类别分离
- **FocalLoss**: 独立的Focal Loss实现

## 旧版损失函数

### `loss_functions.py` ⚠️ (保留但不推荐)
- 包含多种实验性损失函数
- 大部分已被证明无效或有害（如Contrastive Loss）
- 保留用于兼容性，但不应在新代码中使用

## 使用建议

```python
# 推荐使用方式
from training.simplified_loss_functions import OptimalLossCombination

# 创建损失函数
loss_fn = OptimalLossCombination(
    num_classes=4,
    focal_gamma=2.5,
    lambda_focal=1.0,
    lambda_domain=0.3,
    lambda_separation=0.2
)
```

## 消融实验结果
- Focal Loss alone: 94.50%
- +Domain Loss: 97.11% (+2.61%)
- +Separation Loss: 98.01% (+3.51%)
- Contrastive Loss: 25% (严重退化，已移除)