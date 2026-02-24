import torch
import torch.nn as nn
import math

class TokenEmbedding(nn.Module):
    """
    TokenEmbedding 类：
    负责将输入的 Token ID（整数）映射为稠密的连续向量（Embedding Vector）。
    这是 Transformer 模型感知文本语义的第一步。
    """
    def __init__(self, vocab_size, d_model, padding_idx=3):
        """
        参数说明：
        :param vocab_size: 词表总大小。在您的 WMT19 项目中，这个值是 37000。
        :param d_model:    Transformer 内部的隐藏层维度（例如 512）。
        :param padding_idx: 填充位的索引。您的数据集 PAD ID 是 3。
                           设置此参数后，模型会自动将该索引对应的向量初始化为 0，
                           并且在反向传播时不会更新该向量的梯度。
        """
        super(TokenEmbedding, self).__init__()

        # 1. 初始化词嵌入矩阵 (Embedding Matrix)
        # 矩阵形状为 (37000, d_model)，每一行代表一个词的特征向量
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size, 
            embedding_dim=d_model, 
            padding_idx=padding_idx
        )

        # 2. 存储 d_model 用于后续的前向计算缩放
        self.d_model = d_model

    def forward(self, x):
        """
        前向传播逻辑：
        :param x: 输入张量，形状为 (batch_size, seq_len)
                  例如：[[1, 56, 32, 3, 3]]，其中 3 是 PAD
        :return:  输出张量，形状为 (batch_size, seq_len, d_model)
        """

        # Step 1: 执行查表操作
        # 将每个 Token ID 换成 d_model 维度的向量
        x_embedded = self.embedding(x)

        # Step 2: 论文技巧——缩放 Embedding (Scaling)
        # 核心公式：Embedding * sqrt(d_model)
        # 理由：在 Transformer 论文中，这样做的目的是为了让 Embedding 的数值范围
        # 与后续的位置编码 (Positional Encoding) 处于相近的量级，
        # 从而防止在相加时，位置信息掩盖了词语义信息。
        scaled_output = x_embedded * math.sqrt(self.d_model)

        return scaled_output