from torch import nn, optim
from torch.utils.data import Dataset, DataLoader, Subset
import torch.nn.functional as F
from torch import nn
import copy
from transformers import AutoTokenizer, AutoModelForMaskedLM
import pandas as pd
import torch
import os 
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def load_code_dataset(file ='/home/xxxx/code/PE-AWARE-LRP-main-2/data/CodeJudge/CodeJudge_Eval_0shot_easy.json', num=100):
    df = pd.read_json(file)
    if num == None:
        return df
    else:
        return df[:num]

def to_sentiment(rating):
    rating = str(rating)
    if rating == 'positive':
        return 0
    else: 
        return 1

class CodeDataset(Dataset):
    def __init__(self, statement, code, answer, input, source, tokenizer, max_len, no_padding):
        self.statement=statement
        self.code=code
        self.answer=answer
        self.input=input
        self.source=source

        self.tokenizer = tokenizer
        self.max_len = max_len
        self.no_padding = no_padding

    def __len__(self):
        return len(self.statement)
    
    def __getitem__(self, item):
        statement = self.statement[item]
        code = self.code[item]
        answer = self.answer[item]
        input = self.input[item]
        source = self.source[item]

        text = input

        padding = False
        
        if padding:
            encoding = self.tokenizer.encode_plus(
                text,
                add_special_tokens=True,
                max_length=self.max_len,
                return_token_type_ids=True,
                padding='max_length',
                return_attention_mask=True,
                return_tensors='pt',
                truncation=True
            )
        else:
            encoding = self.tokenizer.encode_plus(
                text,
                add_special_tokens=True,
                return_token_type_ids=True,
                return_attention_mask=True,
                return_tensors='pt',
            )
        return {
            'problem_text': text,
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'token_type_ids': encoding['token_type_ids'].flatten(),
            'targets': torch.tensor(0),
        }

def create_data_loader(df, tokenizer, max_len, batch_size, no_padding=False, sampler=None, use_subset=True):
    ds = CodeDataset(
        statement=df['statement'].to_numpy(),
        code=df['code'].to_numpy(),
        answer=df['answer'].to_numpy(),
        input=df['input'].to_numpy(),
        source=df['source'].to_numpy(),
        
        tokenizer=tokenizer,
        max_len=max_len,
        no_padding=no_padding
    )

    # 只在非分布式训练或调试时使用 subset
    # if use_subset and sampler is None:
    #     ds = Subset(ds, range(5000))

    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=sampler is None,  # 如果有 sampler 则禁用 shuffle
        sampler=sampler,
        num_workers=0
    )

if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained('/data/xxxx/Llama-3.1-8B-Instruct')
    MAX_LEN = 512
    BATCH_SIZE = 1

    df = load_code_dataset(num=50)
    test_data_loader = create_data_loader(df, tokenizer, MAX_LEN, BATCH_SIZE)

    for d in test_data_loader:
        input_ids = d["input_ids"]
        attention_mask = d["attention_mask"]
        targets = d["targets"]