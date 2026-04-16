import os, random, re, string
from collections import Counter
from tqdm import tqdm
import pickle

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

import nltk
nltk.download('punkt')
from transformers import T5TokenizerFast
import torch

PAD_IDX = 0
T5_TASK_PREFIX = "translate English to SQL: "

def preprocess_nl(text):
    return T5_TASK_PREFIX + re.sub(r"\s+", " ", text).strip()

def preprocess_sql(text):
    return re.sub(r"\s+", " ", text).strip()

class T5Dataset(Dataset):

    def __init__(self, data_folder, split):
        '''
        Skeleton for the class for performing data processing for the T5 model.

        Some tips for implementation:
            * You should be using the 'google-t5/t5-small' tokenizer checkpoint to tokenize both
              the encoder and decoder output. 
            * You want to provide the decoder some beginning of sentence token. Any extra-id on the
              T5Tokenizer should serve that purpose.
            * Class behavior should be different on the test set.
        '''
        self.split = split
        self.tokenizer = T5TokenizerFast.from_pretrained("google-t5/t5-small")
        self.initial_decoder_input = [self.tokenizer.convert_tokens_to_ids("<extra_id_0>")]
        self.data = self.process_data(data_folder, split, self.tokenizer)
        
    
    def process_data(self, data_folder, split, tokenizer):
        if split not in {"train", "dev", "test"}:
            raise ValueError(f"Unsupported split: {split}")

        nl_lines = load_lines(os.path.join(data_folder, f"{split}.nl"))
        nl_lines = [preprocess_nl(line) for line in nl_lines]
        encoder_ids = [
            tokenizer(line, add_special_tokens=True, padding=False, truncation=False)["input_ids"]
            for line in nl_lines
        ]

        if split == "test":
            return [
                (encoder_tokens, self.initial_decoder_input)
                for encoder_tokens in encoder_ids
            ]

        sql_lines = load_lines(os.path.join(data_folder, f"{split}.sql"))
        sql_lines = [preprocess_sql(line) for line in sql_lines]
        assert len(nl_lines) == len(sql_lines)
        decoder_ids = [
            tokenizer(line, add_special_tokens=True, padding=False, truncation=False)["input_ids"]
            for line in sql_lines
        ]

        return [
            (encoder_tokens, decoder_tokens, self.initial_decoder_input)
            for encoder_tokens, decoder_tokens in zip(encoder_ids, decoder_ids)
        ]
    
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

def normal_collate_fn(batch):
    '''
    Collation function to perform dynamic padding for training and evaluation with the
    development or validation set.

    Inputs:
        * batch (List[Any]): batch is a list of length batch_size, where each index contains what
                             the dataset __getitem__ function returns.

    Returns: To be compatible with the provided training loop, you should be returning
        * encoder_ids: The input ids of shape BxT to be fed into the T5 encoder.
        * encoder_mask: Mask of shape BxT associated with padding tokens in the encoder input
        * decoder_inputs: Decoder input ids of shape BxT' to be fed into T5 decoder.
        * decoder_targets: The target tokens with which to train the decoder (the tokens following each decoder input)
        * initial_decoder_inputs: The very first input token to be decoder (only to be used in evaluation)
    '''
    encoder_ids = [torch.LongTensor(example[0]) for example in batch]
    decoder_targets = [torch.LongTensor(example[1]) for example in batch]
    initial_decoder_inputs = [torch.LongTensor(example[2]) for example in batch]
    decoder_inputs = [
        torch.cat((initial_decoder_input, decoder_target[:-1]))
        for initial_decoder_input, decoder_target in zip(initial_decoder_inputs, decoder_targets)
    ]

    encoder_ids = pad_sequence(encoder_ids, batch_first=True, padding_value=PAD_IDX)
    encoder_mask = (encoder_ids != PAD_IDX).long()
    decoder_inputs = pad_sequence(decoder_inputs, batch_first=True, padding_value=PAD_IDX)
    decoder_targets = pad_sequence(decoder_targets, batch_first=True, padding_value=PAD_IDX)
    initial_decoder_inputs = pad_sequence(initial_decoder_inputs, batch_first=True, padding_value=PAD_IDX)

    return encoder_ids, encoder_mask, decoder_inputs, decoder_targets, initial_decoder_inputs

def test_collate_fn(batch):
    '''
    Collation function to perform dynamic padding for inference on the test set.

    Inputs:
        * batch (List[Any]): batch is a list of length batch_size, where each index contains what
                             the dataset __getitem__ function returns.

    Recommended returns: 
        * encoder_ids: The input ids of shape BxT to be fed into the T5 encoder.
        * encoder_mask: Mask of shape BxT associated with padding tokens in the encoder input
        * initial_decoder_inputs: The very first input token to be decoder (only to be used in evaluation)
    '''
    encoder_ids = [torch.LongTensor(example[0]) for example in batch]
    initial_decoder_inputs = [torch.LongTensor(example[1]) for example in batch]

    encoder_ids = pad_sequence(encoder_ids, batch_first=True, padding_value=PAD_IDX)
    encoder_mask = (encoder_ids != PAD_IDX).long()
    initial_decoder_inputs = pad_sequence(initial_decoder_inputs, batch_first=True, padding_value=PAD_IDX)

    return encoder_ids, encoder_mask, initial_decoder_inputs

def get_dataloader(batch_size, split):
    data_folder = 'data'
    dset = T5Dataset(data_folder, split)
    shuffle = split == "train"
    collate_fn = normal_collate_fn if split != "test" else test_collate_fn

    dataloader = DataLoader(dset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)
    return dataloader

def load_t5_data(batch_size, test_batch_size):
    train_loader = get_dataloader(batch_size, "train")
    dev_loader = get_dataloader(test_batch_size, "dev")
    test_loader = get_dataloader(test_batch_size, "test")
    
    return train_loader, dev_loader, test_loader


def load_lines(path):
    with open(path, 'r') as f:
        lines = f.readlines()
        lines = [line.strip() for line in lines]
    return lines

def load_prompting_data(data_folder):
    train_x = load_lines(os.path.join(data_folder, 'train.nl'))
    train_y = load_lines(os.path.join(data_folder, 'train.sql'))
    dev_x = load_lines(os.path.join(data_folder, 'dev.nl'))
    dev_y = load_lines(os.path.join(data_folder, 'dev.sql'))
    test_x = load_lines(os.path.join(data_folder, 'test.nl'))

    assert len(train_x) == len(train_y)
    assert len(dev_x) == len(dev_y)

    return train_x, train_y, dev_x, dev_y, test_x

def _tokenize_for_q4(tokenizer, lines):
    return tokenizer(lines, add_special_tokens=True, padding=False, truncation=False)["input_ids"]

def compute_q4_split_statistics(tokenizer, nl_lines, sql_lines):
    nl_token_ids = _tokenize_for_q4(tokenizer, nl_lines)
    sql_token_ids = _tokenize_for_q4(tokenizer, sql_lines)

    nl_vocab = {token_id for token_list in nl_token_ids for token_id in token_list}
    sql_vocab = {token_id for token_list in sql_token_ids for token_id in token_list}

    return {
        "Number of examples": len(nl_lines),
        "Mean sentence length": sum(len(token_list) for token_list in nl_token_ids) / len(nl_token_ids),
        "Mean SQL query length": sum(len(token_list) for token_list in sql_token_ids) / len(sql_token_ids),
        "Vocabulary size (natural language)": len(nl_vocab),
        "Vocabulary size (SQL)": len(sql_vocab),
    }

def compute_q4_statistics(data_folder='data'):
    tokenizer = T5TokenizerFast.from_pretrained("google-t5/t5-small")
    train_x, train_y, dev_x, dev_y, _ = load_prompting_data(data_folder)

    before_preprocessing = {
        "train": compute_q4_split_statistics(tokenizer, train_x, train_y),
        "dev": compute_q4_split_statistics(tokenizer, dev_x, dev_y),
    }

    preprocessed_train_x = [preprocess_nl(line) for line in train_x]
    preprocessed_train_y = [preprocess_sql(line) for line in train_y]
    preprocessed_dev_x = [preprocess_nl(line) for line in dev_x]
    preprocessed_dev_y = [preprocess_sql(line) for line in dev_y]

    after_preprocessing = {
        "train": compute_q4_split_statistics(tokenizer, preprocessed_train_x, preprocessed_train_y),
        "dev": compute_q4_split_statistics(tokenizer, preprocessed_dev_x, preprocessed_dev_y),
    }

    return before_preprocessing, after_preprocessing

def print_q4_statistics_table(title, statistics):
    print(f"\n{title}")
    print("| Statistics Name | Train | Dev |")
    print("| --- | ---: | ---: |")

    for name in statistics["train"]:
        train_value = statistics["train"][name]
        dev_value = statistics["dev"][name]

        if isinstance(train_value, float):
            train_value = f"{train_value:.2f}"
            dev_value = f"{dev_value:.2f}"

        print(f"| {name} | {train_value} | {dev_value} |")

def print_q4_statistics(data_folder='data'):
    before_preprocessing, after_preprocessing = compute_q4_statistics(data_folder)
    print_q4_statistics_table("Table 1: Before pre-processing", before_preprocessing)
    print_q4_statistics_table("Table 2: After pre-processing", after_preprocessing)

