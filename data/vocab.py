"""
vocab.py

作用：
1. 构建词表
2. 提供 word -> id
3. 提供 id -> word
"""

class Vocab:
    def __init__(self, sentences):
        """
        sentences: list of list
        例如：
        [
            ["我", "爱", "你"],
            ["你好"]
        ]
        """

        # 特殊符号
        self.PAD = "<PAD>"
        self.BOS = "<BOS>"
        self.EOS = "<EOS>"
        self.UNK = "<UNK>"

        # 初始化词表
        self.word2id = {}
        self.id2word = {}

        # 先加入特殊符号
        special_tokens = [self.PAD, self.BOS, self.EOS, self.UNK]

        for token in special_tokens:
            self._add_word(token)

        # 遍历所有句子
        for sentence in sentences:
            for word in sentence:
                self._add_word(word)

        # 保存特殊符号的 id
        self.pad_id = self.word2id[self.PAD]
        self.bos_id = self.word2id[self.BOS]
        self.eos_id = self.word2id[self.EOS]
        self.unk_id = self.word2id[self.UNK]

    def _add_word(self, word):
        """
        如果词不在词表中，则加入
        """
        if word not in self.word2id:
            idx = len(self.word2id)
            self.word2id[word] = idx
            self.id2word[idx] = word

    def encode(self, sentence):
        """
        把一个句子（list）转换为 id list
        """
        return [
            self.word2id.get(word, self.unk_id)
            for word in sentence
        ]

    def decode(self, ids):
        """
        把 id list 转换回词
        """
        return [
            self.id2word.get(i, self.UNK)
            for i in ids
        ]

    def __len__(self):
        return len(self.word2id)