# model/attention.py

import torch
import torch.nn as nn
import math

class MultiHeadAttention(nn.Module):
    """
    MultiHeadAttention 类：
    Transformer 的心脏。它通过将向量拆分成多个“头”，让模型能同时从多个维度（语义、语法、指代等）
    去学习词与词之间的关系。
    """
    def __init__(self, d_model, num_heads):
        """
        初始化多头注意力。
        :param d_model:   输入向量的维度（例如 512）。
        :param num_heads: 注意力头的数量（例如 8）。
        """
        super().__init__()

        # 确保 d_model 能被 num_heads 整除，这是为了平分维度。
        # 例如：512 维拆给 8 个头，每个头负责 64 维。
        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads # 每个头分配到的子空间维度

        # 1. 定义三个线性变换矩阵 W_q, W_k, W_v
        # 它们的作用是将输入的同一个词映射成三种不同的“身份”：
        # Q (Query)：去查询别人的信息
        # K (Key)：被别人查询的索引
        # V (Value)：包含的信息内容
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)

        # 2. 最后的输出投影层，将所有头拼接后的结果再次融合
        self.fc_out = nn.Linear(d_model, d_model)

    def forward(self, query, key, value, mask=None):
        """
        前向计算逻辑。
        :param query: 查询张量 (batch_size, seq_len_q, d_model)
        :param key:   键张量   (batch_size, seq_len_k, d_model)
        :param value: 值张量   (batch_size, seq_len_k, d_model)
        :param mask:  掩码张量 (例如用于屏蔽 PAD 或者防止 Decoder 看到未来)
        """
        B = query.shape[0] # 获取 Batch Size

        # --- 步骤 1：线性变换 ---
        # 得到 Q, K, V。形状仍然是 (B, L, d_model)
        Q = self.W_q(query)
        K = self.W_k(key)
        V = self.W_v(value)

        # --- 步骤 2：拆头 (Split Heads) ---
        # 这一步最关键：将 d_model 维度拆成 (num_heads, d_k)
        # 然后通过 transpose(1, 2) 把 head 维度提到前面。
        # 最终形状：(batch_size, num_heads, seq_len, d_k)
        # 这样做的目的是为了让矩阵乘法在 batch 和 head 维度上并行。
        Q = Q.view(B, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(B, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(B, -1, self.num_heads, self.d_k).transpose(1, 2)

        # --- 步骤 3：计算缩放点积注意力 (Scaled Dot-Product Attention) ---
        # 计算 Q 和 K 的相似度分数。
        # 结果形状：(B, heads, seq_len_q, seq_len_k)
        # 这里的 math.sqrt(self.d_k) 即公式中的 $\sqrt{d_k}$，
        # 作用是防止点积数值过大，导致 Softmax 梯度消失。
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        # --- 步骤 4：掩码处理 (Masking) ---
        # 如果传入了 mask（比如您的 PAD ID=3 对应的位置），
        # 就要把这些位置的分数设为负无穷 (-inf)。
        # 这样在 Softmax 之后，这些位置的权重就变成了 0，模型就不会“看”它们。
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        # --- 步骤 5：归一化 (Softmax) ---
        # 对最后一个维度（K 维度）进行 Softmax，使得权重和为 1。
        attn = torch.softmax(scores, dim=-1)

        # --- 步骤 6：加权求和 ---
        # 用权重 attn 去乘以 V，提取出感兴趣的信息内容。
        # 形状：(B, heads, seq_len_q, d_k)
        out = torch.matmul(attn, V)

        # --- 步骤 7：拼接回原维度 (Concatenate) ---
        # 先把 head 维度转回去：(B, seq_len_q, heads, d_k)
        # 然后利用 view 强行合并最后两个维度成 d_model。
        # contiguous() 是为了在内存中重新排列张量，防止后续报错。
        out = out.transpose(1, 2).contiguous().view(B, -1, self.d_model)

        # --- 步骤 8：最后的投影 ---
        # 综合所有头的信息，得到最终输出。
        out = self.fc_out(out)

        return out
