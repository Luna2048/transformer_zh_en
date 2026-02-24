# model/mask.py

import torch

def generate_square_subsequent_mask(size):
    """
    1️⃣ 生成下三角掩码矩阵（Look-ahead Mask / Causal Mask）。
    作用：在 Decoder 中，防止模型在预测第 t 个词时“偷看”到第 t+1 个及以后的词。
    
    :param size: 序列的长度 (seq_len)
    :return: 形状为 (1, 1, size, size) 的布尔张量 (True 表示可见，False 表示遮挡)
    """
    # torch.ones(size, size) 生成全 1 方阵
    # torch.tril 保留对角线及左下角区域，右上角变为 0
    # .bool() 将 1 变成 True，0 变成 False
    mask = torch.tril(torch.ones(size, size)).bool()
    
    # 增加 Batch 和 Head 维度，以适配 MultiHeadAttention 的 (B, H, L, L) 形状
    mask = mask.unsqueeze(0).unsqueeze(0)
    return mask

def create_padding_mask(seq, pad_idx=3):
    """
    2️⃣ 生成填充掩码（Padding Mask）。
    作用：找出句子中为了对齐长度而补充的 [PAD] 占位符（ID 为 3 的地方），
          告诉注意力机制在计算时忽略这些没有实际语义的词。
          
    :param seq: 输入的 Token ID 张量，形状为 (batch_size, seq_len)
    :param pad_idx: 填充符的 ID，您的 WMT19 数据集中为 3
    :return: 形状为 (batch_size, 1, 1, seq_len) 的布尔张量
    """
    # 逻辑判断：如果不等于 PAD ID，就是有效词 (True)；等于 PAD ID 就是无效词 (False)
    # 增加维度同样是为了后续和 Attention 分数矩阵相加或相乘时能触发广播机制
    mask = (seq != pad_idx).unsqueeze(1).unsqueeze(2)
    return mask

def create_combined_mask(tgt, pad_idx=3):
    """
    3️⃣ 生成组合掩码（Combined Mask）。
    作用：专门为 Decoder 的第一层 (Masked Self-Attention) 服务。
          它需要同时满足两个条件：既不能是 [PAD]，也不能是未来的词。
          
    :param tgt: 目标序列 ID，形状为 (batch_size, tgt_len)
    :param pad_idx: 填充符 ID
    :return: 形状为 (batch_size, 1, tgt_len, tgt_len) 的组合布尔掩码
    """
    # 1. 获取目标序列的填充掩码 (屏蔽 PAD)
    padding_mask = create_padding_mask(tgt, pad_idx)
    
    # 2. 获取防止看未来的三角掩码
    seq_len = tgt.size(1)
    # 将生成的三角掩码放到与 tgt 相同的设备 (CPU/GPU) 上
    look_ahead_mask = generate_square_subsequent_mask(seq_len).to(tgt.device)
    
    # 3. 逻辑与 (&)：只有当 padding_mask 为 True 且 look_ahead_mask 为 True 时，结果才为 True
    combined_mask = padding_mask & look_ahead_mask
    
    return combined_mask