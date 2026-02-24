# model/decoder.py

import torch
import torch.nn as nn

# 导入之前定义的组件
from model.attention import MultiHeadAttention
from model.feed_forward import FeedForward

class DecoderLayer(nn.Module):
    """
    DecoderLayer 类：
    这是解码器的核心单元。相比 EncoderLayer，它多了一个“交叉注意力”子层，
    用于将解码器的当前状态与编码器的输出（源语言特征）进行关联。
    """
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        """
        :param d_model:   隐藏层维度（512）
        :param num_heads: 注意力头的数量（8）
        :param d_ff:      前馈网络中间层维度（2048）
        :param dropout:   丢弃率
        """
        super().__init__()

        # 1. 掩码自注意力机制 (Masked Self-Attention)
        # 作用：让解码器只关注已经生成的单词，不能“偷看”未来的词。
        self.self_attn = MultiHeadAttention(d_model, num_heads)

        # 2. 交叉注意力机制 (Cross Attention / Encoder-Decoder Attention)
        # 作用：让解码器根据当前翻译的进度，去编码器的输出里“找重点”。
        # 比如翻译到 "Apple" 时，它会去原文里找“苹果”这个词的特征。
        self.cross_attn = MultiHeadAttention(d_model, num_heads)

        # 3. 前馈神经网络 (Feed Forward)
        self.feed_forward = FeedForward(d_model, d_ff)

        # 层归一化：每一层子层后都需要进行归一化，总共三个子层
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        # Dropout：防止过拟合
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, enc_output, tgt_mask=None, src_mask=None):
        """
        前向传播逻辑：
        :param x:          目标序列（英文）的输入，形状为 (batch_size, tgt_seq_len, d_model)
        :param enc_output: 编码器的最终输出（中文特征），形状为 (batch_size, src_seq_len, d_model)
        :param tgt_mask:   目标序列掩码（Look-ahead Mask），防止模型看到未来的词
        :param src_mask:   源序列掩码（Padding Mask），屏蔽掉原文中的 [PAD] 占位符
        """

        # ===== 1️⃣ 子层：掩码自注意力 (Masked Self-Attention) =====
        # 这里的 Q, K, V 全部来自目标序列 x。
        # 注意传入了 tgt_mask，这是翻译任务的关键，保证了因果性（Causality）。
        _x = self.self_attn(x, x, x, tgt_mask)
        x = x + self.dropout(_x) # 残差连接
        x = self.norm1(x)         # 层归一化

        # ===== 2️⃣ 子层：交叉注意力 (Cross Attention) =====
        # 这里的 Q 来自解码器上一层的输出 (x) -> 表示“我现在缺什么信息”
        # 这里的 K, V 来自编码器的输出 (enc_output) -> 表示“原文里有什么信息”
        # 这一步实现了源语言到目标语言的信息对齐。
        _x = self.cross_attn(x, enc_output, enc_output, src_mask)
        x = x + self.dropout(_x) # 残差连接
        x = self.norm2(x)         # 层归一化

        # ===== 3️⃣ 子层：前馈网络 (Feed Forward) =====
        # 对融合了原文信息后的特征进行非线性处理
        _x = self.feed_forward(x)
        x = x + self.dropout(_x) # 残差连接
        x = self.norm3(x)         # 层归一化

        return x