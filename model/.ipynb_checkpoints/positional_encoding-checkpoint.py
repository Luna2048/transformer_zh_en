import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    """
    PositionalEncoding 类：
    由于 Transformer 内部没有循环结构（RNN）或卷积结构（CNN），
    该模块通过数学公式生成位置向量，赋予模型理解“词序”的能力。
    """
    def __init__(self, d_model, max_len=5000):
        """
        初始化位置编码矩阵。
        :param d_model: Transformer 的隐藏层维度。必须与 TokenEmbedding 的 d_model 一致。
        :param max_len: 预定义的模型能处理的最大句子长度。
                        WMT19 数据集通常设定为 256 或 512 足够，默认 5000 是非常保险的。
        """
        super(PositionalEncoding, self).__init__()

        # 1. 创建一个全零的矩阵，用于存放所有位置的编码向量
        # 形状为 (max_len, d_model)
        pe = torch.zeros(max_len, d_model)

        # 2. 生成一个位置索引序列 [0, 1, 2, ..., max_len-1]
        # 并通过 unsqueeze(1) 将其形状变为 (max_len, 1)，方便后续矩阵运算
        position = torch.arange(0, max_len).unsqueeze(1).float()

        # 3. 计算正弦和余弦函数的“分母”项（即波长/频率调节项）
        # 公式依据：10000^(2i/d_model)
        # 这里使用了 log 和 exp 的数学变换来提高数值计算的稳定性
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        # 4. 根据论文公式填充矩阵：
        # pe(pos, 2i)   = sin(pos / 10000^(2i/d_model))  -> 填充偶数索引列
        # pe(pos, 2i+1) = cos(pos / 10000^(2i/d_model))  -> 填充奇数索引列
        # [:, 0::2] 表示从第 0 列开始，步长为 2（即所有偶数列）
        pe[:, 0::2] = torch.sin(position * div_term)
        # [:, 1::2] 表示从第 1 列开始，步长为 2（即所有奇数列）
        pe[:, 1::2] = torch.cos(position * div_term)

        # 5. 增加 Batch 维度，形状变为 (1, max_len, d_model)
        # 这样做是为了后续与输入的 Token Embedding 直接相加（利用广播机制）
        pe = pe.unsqueeze(0)

        # 6. 核心步骤：注册为 buffer
        # register_buffer 的作用是：
        #   - 告诉 PyTorch 这个张量是模型状态的一部分，但不参与梯度更新（不可训练）。
        #   - 在保存模型 (state_dict) 时，它会被保存下来。
        #   - 在移动模型到 GPU 时，它会自动跟着移动。
        self.register_buffer("pe", pe)

    def forward(self, x):
        """
        前向传播：将位置信息融合到词向量中。
        :param x: 经过 TokenEmbedding 后的张量，形状为 (batch_size, seq_len, d_model)
        :return:  融合了位置信息后的张量，形状不变
        """
        # 获取当前输入句子的实际长度
        seq_len = x.size(1)

        # 从预生成的 pe 矩阵中截取前 seq_len 个位置的编码
        # 注意：pe 的形状是 (1, max_len, d_model)，截取后与 x 相加
        # 加法操作会触发广播机制，自动应用到 batch 中的每一个样本
        x = x + self.pe[:, :seq_len, :]

        return x