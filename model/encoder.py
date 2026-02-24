# model/encoder.py

import torch
import torch.nn as nn

# 导入我们之前编写并记下的模块
from model.attention import MultiHeadAttention
from model.feed_forward import FeedForward

class EncoderLayer(nn.Module):
    """
    EncoderLayer 类：
    这是编码器的一个基本单元（层）。
    每一层都包含两个主要的子层：
    1. 多头自注意力机制 (Multi-Head Self-Attention)
    2. 逐位置前馈神经网络 (Position-wise Feed-Forward Network)
    """
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        """
        :param d_model:   隐藏层维度（例如 512）
        :param num_heads: 注意力头的数量（例如 8）
        :param d_ff:      前馈网络的中间层维度（例如 2048）
        :param dropout:   丢弃率，用于防止模型在 WMT19 这样的大数据集上过拟合
        """
        super().__init__()

        # 1. 自注意力子层：Q, K, V 全部来自上一层的输出
        self.self_attn = MultiHeadAttention(d_model, num_heads)

        # 2. 前馈神经网络子层：对注意力提取的信息进行非线性转换
        self.feed_forward = FeedForward(d_model, d_ff)

        # 3. 层归一化 (Layer Normalization)：
        # Transformer 核心技巧，用于稳定每一层的训练，防止梯度消失或爆炸
        # norm1 用于自注意力之后，norm2 用于前馈网络之后
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        # 4. Dropout 层：随机将部分神经元输出置零，增强模型的泛化能力
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        """
        前向传播：
        :param x:    输入张量 (batch_size, seq_len, d_model)
        :param mask: 掩码张量，主要用于屏蔽 [PAD] Token (ID 为 3)
        """
        
        # --- 子层 1：自注意力 (Self-Attention) ---
        # 步骤 A：计算注意力。由于是 Encoder，Query/Key/Value 都是 x 自己
        attn_out = self.self_attn(x, x, x, mask)
        
        # 步骤 B：残差连接 (Residual Connection)。
        # 核心公式：x = x + Sublayer(x)。
        # 这允许信息直接流向更深的层，解决了深层网络的训练难题。
        x = x + self.dropout(attn_out)
        
        # 步骤 C：层归一化。
        # 这里采用的是 Post-LN (训练较稳，但学习率需要精调)
        x = self.norm1(x)

        # --- 子层 2：前馈网络 (Feed Forward) ---
        # 步骤 A：进行非线性变换
        ff_out = self.feed_forward(x)
        
        # 步骤 B：再次残差连接
        x = x + self.dropout(ff_out)
        
        # 步骤 C：再次层归一化
        x = self.norm2(x)

        return x



class Encoder(nn.Module):
    """
    Encoder 类：
    由多个 EncoderLayer 堆叠而成。
    它的输出被称为 "Memory"，将作为 Decoder 的上下文参考信息。
    """
    def __init__(self, num_layers, d_model, num_heads, d_ff, dropout=0.1):
        """
        :param num_layers: 堆叠层的数量（Transformer Base 默认是 6 层）
        """
        super().__init__()

        # 使用 nn.ModuleList 动态创建多层堆叠
        # ModuleList 类似于 Python 列表，但它能让 PyTorch 识别到里面的参数需要更新
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

    def forward(self, x, mask=None):
        """
        前向传播：
        :param x:    经过 TokenEmbedding 和 PositionalEncoding 后的张量
        :param mask: Padding Mask，用于告诉模型哪些地方是填充符
        """
        # 逐层传递
        for layer in self.layers:
            # 每一层的输出作为下一层的输入
            x = layer(x, mask)

        # 最终输出的 x 形状依然是 (batch_size, seq_len, d_model)
        # 它包含了整个句子的深度上下文语义
        return x