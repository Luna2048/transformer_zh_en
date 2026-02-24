# train.py

import torch
import torch.nn as nn
import torch.optim as optim

from model.transformer import Transformer


# ========= 超参数 =========
src_vocab_size = 50
tgt_vocab_size = 50
d_model = 16
num_heads = 4
num_layers = 2
d_ff = 64
seq_len = 10
batch_size = 8
epochs = 10
lr = 0.001

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ========= 模型 =========
model = Transformer(
    src_vocab_size,
    tgt_vocab_size,
    d_model,
    num_heads,
    num_layers,
    d_ff
).to(device)


criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=lr)


# ========= 伪造数据 =========
# 任务：让模型学会复制输入（简单任务）

for epoch in range(epochs):

    # 随机生成输入
    src = torch.randint(0, src_vocab_size, (batch_size, seq_len)).to(device)
    tgt = src.clone()  # 复制任务

    # decoder 输入右移一位（teacher forcing）
    tgt_input = tgt[:, :-1]
    tgt_output = tgt[:, 1:]

    # 前向
    output = model(src, tgt_input)

    # reshape 计算 loss
    output = output.reshape(-1, tgt_vocab_size)
    tgt_output = tgt_output.reshape(-1)

    loss = criterion(output, tgt_output)

    # 反向传播
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")