# PG_MSAC_Net/models/MSR.py

"""
Multilayer Sparse Regularization (MSR) Module
参考论文 "Deep Multilayer Sparse Regularization Time-Varying Transfer Learning Networks..." (5.pdf)
"""

import torch
import torch.nn as nn


class MSR(nn.Module):
    """
    多层稀疏正则化模块，用于增强特征在变工况下的泛化能力。
    这是一个即插即用的模块，可以添加到任何特征提取器的输出后。
    """

    def __init__(self, epsilon=1e-8):
        super(MSR, self).__init__()
        self.epsilon = epsilon
        print("MSR (Multilayer Sparse Regularization) module initialized.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        对输入的特征张量x进行行和列的稀疏正则化。
        x 的形状应为 [batch_size, feature_dim]
        """

        # 确保输入是二维的
        if x.dim() > 2:
            x = x.view(x.size(0), -1)

        # --- 第一步: 行正则化 (Row Regularization) ---
        # 对应论文中的公式 (1)
        # 目标是实现 "population sparsity"，确保每个样本的激活特征是稀疏的。

        # 计算行L2范数
        row_norm = torch.sqrt(torch.sum(x ** 2, dim=1, keepdim=True) + self.epsilon)
        # 对行进行归一化
        x_row_normalized = x / row_norm

        # --- 第二步: 列正则化 (Column Regularization) ---
        # 对应论文中的公式 (2)
        # 目标是实现特征的高分散性，防止少数特征被持续激活。

        # 计算列L2范数
        col_norm = torch.sqrt(torch.sum(x_row_normalized ** 2, dim=0, keepdim=True) + self.epsilon)
        # 对列进行归一化
        x_col_normalized = x_row_normalized / col_norm

        return x_col_normalized