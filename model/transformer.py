# model/transformer.py

import torch
import torch.nn as nn

# 导入各个子模块（请确保这些路径与您的工程目录结构一致）
from model.embedding import TokenEmbedding
from model.positional_encoding import PositionalEncoding
from model.encoder import Encoder
from model.decoder import DecoderLayer

# 导入刚才在 mask.py 中写好的三个掩码生成函数
from model.mask import create_padding_mask, create_combined_mask

class Decoder(nn.Module):
    """
    Decoder 堆叠类：
    负责将单个的 DecoderLayer 复制并堆叠 N 层。
    """
    def __init__(self, num_layers, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        # 使用 nn.ModuleList 按层数堆叠 DecoderLayer
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

    def forward(self, x, enc_output, tgt_mask=None, src_mask=None):
        """
        :param x: 目标语言的 Embedding 输出
        :param enc_output: Encoder 传递过来的中文语义信息
        :param tgt_mask: 目标语言的组合掩码（防未来 + 防 PAD）
        :param src_mask: 源语言的填充掩码（防原文的 PAD）
        """
        for layer in self.layers:
            # 依次通过每一层进行解码计算
            x = layer(x, enc_output, tgt_mask, src_mask)
        return x

class Transformer(nn.Module):
    """
    Transformer 核心大类：
    负责打通整个前向传播流：输入数据 -> 掩码生成 -> 编码 -> 解码 -> 输出概率分布。
    """
    def __init__(
        self,
        src_vocab_size,
        tgt_vocab_size,
        d_model=16,       # 维度 (Jupyter 测试用 16，正式训练建议调为 512)
        num_heads=4,      # 注意力头数 (测试用 4，正式训练建议调为 8)
        num_layers=2,     # 层数 (测试用 2，正式训练建议调为 6)
        d_ff=64,          # 前馈网络维度 (测试用 64，正式训练建议调为 2048)
        dropout=0.1,
        max_len=100       # 序列最大支持长度
    ):
        super().__init__()

        # 1. 词嵌入模块 (将 ID 转为稠密向量)
        self.src_embedding = TokenEmbedding(src_vocab_size, d_model)
        self.tgt_embedding = TokenEmbedding(tgt_vocab_size, d_model)

        # 2. 位置编码模块 (补充序列的绝对位置信息)
        self.pos_encoding = PositionalEncoding(d_model, max_len)

        # 3. 编码器 (Encoder)：负责理解源序列
        self.encoder = Encoder(num_layers, d_model, num_heads, d_ff, dropout)

        # 4. 解码器 (Decoder)：负责生成目标序列
        self.decoder = Decoder(num_layers, d_model, num_heads, d_ff, dropout)

        # 5. 最终投影层 (Linear)：将特征维度映射回词表大小，以便计算每个词的概率
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)

    def forward(self, src, tgt):
        """
        前向传播 (Forward Pass)：
        :param src: 源语言 (中文) 的 Token IDs, 形状 [Batch_Size, Src_Len]
        :param tgt: 目标语言 (英文) 的 Token IDs, 形状 [Batch_Size, Tgt_Len]
        :return: 预测输出, 形状 [Batch_Size, Tgt_Len, Vocab_Size]
        """
        
        # ==========================================================
        # 步骤 1：生成掩码 (Masks)
        # 这也是修复报错的关键，确保 PAD 不参与计算，未来词不被泄露
        # ==========================================================
        
        # 源语言的 Padding Mask (屏蔽 src 中的 PAD，ID默认为3)
        # .to(src.device) 确保掩码和数据在同一个设备 (CPU 或 GPU)
        src_mask = create_padding_mask(src, pad_idx=3).to(src.device)
        
        # 目标语言的 Combined Mask (屏蔽 tgt 中的 PAD + 防止看到未来的词)
        tgt_mask = create_combined_mask(tgt, pad_idx=3).to(tgt.device)

        # ==========================================================
        # 步骤 2：嵌入 (Embedding) + 位置编码 (Positional Encoding)
        # ==========================================================
        src_emb = self.pos_encoding(self.src_embedding(src))
        tgt_emb = self.pos_encoding(self.tgt_embedding(tgt))

        # ==========================================================
        # 步骤 3：编码器前向传播
        # ==========================================================
        # 将输入序列和对应的掩码传给 Encoder
        enc_output = self.encoder(src_emb, mask=src_mask)

        # ==========================================================
        # 步骤 4：解码器前向传播
        # ==========================================================
        # Decoder 需要自己的输入(tgt_emb)、Encoder的记忆(enc_output)，
        # 以及两个掩码：tgt_mask 用于自注意力，src_mask 用于交叉注意力。
        dec_output = self.decoder(tgt_emb, enc_output, tgt_mask=tgt_mask, src_mask=src_mask)

        # ==========================================================
        # 步骤 5：输出线性映射
        # ==========================================================
        output = self.fc_out(dec_output)

        return output