import torch
import torch.nn as nn

class FeedForward(nn.Module):
    """
    FeedForward 类：
    在 Transformer 的每一层中，Multi-Head Attention 之后都会紧跟着这个模块。
    它的特点是“逐位置（Point-wise）”，即对序列中的每一个位置的向量进行相同的变换。
    """
    def __init__(self, d_model, d_ff):
        """
        初始化 FFN 层。
        :param d_model: Transformer 的隐藏层维度（例如 512）。
        :param d_ff:    中间层的维度。论文中通常设定为 d_model 的 4 倍（例如 2048）。
                        这个较大的中间层允许模型学习更复杂的非线性特征。
        """
        super().__init__()

        # 第一层线性变换：将维度从 d_model 映射到一个更高的空间 d_ff
        # (batch_size, seq_len, d_model) -> (batch_size, seq_len, d_ff)
        self.linear1 = nn.Linear(d_model, d_ff)

        # 非线性激活函数：为模型引入非线性建模能力。
        # 现代实现中有时也会使用 GELU，但原始论文使用的是 ReLU。
        self.relu = nn.ReLU()

        # 第二层线性变换：将维度从 d_ff 映射回 d_model，以便进行残差连接
        # (batch_size, seq_len, d_ff) -> (batch_size, seq_len, d_model)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        """
        前向传播逻辑：
        :param x: 输入张量，形状为 (batch_size, seq_len, d_model)
        :return:  经过特征变换后的张量，形状依然是 (batch_size, seq_len, d_model)
        """

        # Step 1: 升维。
        # 将每个词的特征扩展到 2048 维（假设 d_ff=2048），在更高维度的空间寻找特征。
        x = self.linear1(x)

        # Step 2: 激活。
        # 过滤掉小于 0 的信号，只保留重要的特征。
        x = self.relu(x)

        # Step 3: 降维。
        # 将特征压缩回 d_model 维度，以便与之前的注意力结果进行融合（相加）。
        x = self.linear2(x)

        return x