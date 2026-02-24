# data/dataloader.py

import torch
from torch.utils.data import IterableDataset, DataLoader

class WMT19Dataset(torch.utils.data.Dataset):
    """
    针对 Hugging Face Arrow 数据集对象的包装器。
    因为数据已经通过 concatenate_datasets 加载到了内存/磁盘映射中，
    我们可以直接按索引访问。
    """
    def __init__(self, hf_dataset, tokenizer, max_len=128):
        """
        :param hf_dataset: 也就是你代码里的 'ds' 对象
        :param tokenizer: 分词器
        :param max_len: 句子最大长度
        """
        self.dataset = hf_dataset
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        # 返回数据集的总行数
        return len(self.dataset)

    def __getitem__(self, idx):
        """
        根据索引获取单条数据并进行编码。
        """
        example = self.dataset[idx]
        
        # WMT19 Arrow 文件的结构通常是 {'translation': {'en': '...', 'zh': '...'}}
        # 或者直接是 {'en': '...', 'zh': '...'}
        if 'translation' in example:
            src_text = example['translation']['zh']
            tgt_text = example['translation']['en']
        else:
            src_text = example['zh']
            tgt_text = example['en']

        # 使用分词器将文本转为 ID 列表
        # .ids 是因为 tokenizers 库返回的是 Encoding 对象
        src_ids = self.tokenizer.encode(src_text, max_length=self.max_len, truncation=True)
        tgt_ids = self.tokenizer.encode(tgt_text, max_length=self.max_len, truncation=True)

        return {"src_ids": src_ids, "tgt_ids": tgt_ids}

def collate_fn(batch, pad_idx=3):
    """
    整理函数：将一个 Batch 内不同长度的序列填充到相同长度。
    """
    src_list = [torch.tensor(item['src_ids']) for item in batch]
    tgt_list = [torch.tensor(item['tgt_ids']) for item in batch]
    
    # 自动 Padding
    # batch_first=True -> (Batch, Seq_Len)
    src_padded = torch.nn.utils.rnn.pad_sequence(
        src_list, batch_first=True, padding_value=pad_idx
    )
    tgt_padded = torch.nn.utils.rnn.pad_sequence(
        tgt_list, batch_first=True, padding_value=pad_idx
    )
    
    return src_padded, tgt_padded

def get_dataloader(hf_dataset, tokenizer, batch_size, max_len=128, shuffle=True):
    """
    获取 DataLoader。
    :param hf_dataset: 合并后的数据集对象 ds
    """
    dataset = WMT19Dataset(hf_dataset, tokenizer, max_len)
    
    return DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=shuffle, # 因为是常规 Dataset，现在支持随机打乱了
        collate_fn=collate_fn
    )