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
import json
import re
from nltk.stem import WordNetLemmatizer
PAD_IDX = 0

# --- Load the schema ---
with open("data/flight_database.schema", "r") as f:
    schema = json.load(f)
schema_dict = schema["ents"]

# --- Step 1: Get relevant tables based on query ---
lemmatizer = WordNetLemmatizer()

def get_relevant_tables(nl_query, schema_dict, tokenizer, max_model_tokens):
    """
    Select tables and columns relevant to the NL query while respecting a token budget.

    Args:
        nl_query (str): Natural language query.
        schema_dict (dict): {table_name: {col_name: col_type}}
        tokenizer: T5 tokenizer
        max_model_tokens (int): token budget available for schema

    Returns:
        dict: {table_name: {col_name: col_type}} selected for input
    """
    if max_model_tokens <= 0:
        return {}

    # Tokenize & lemmatize the NL query
    nl_words = re.findall(r'\w+', nl_query.lower())
    nl_lemmas = set(lemmatizer.lemmatize(w) for w in nl_words)

    # Score tables by relevance
    table_scores = []
    for table, cols in schema_dict.items():
        table_words = table.lower().split('_')
        table_lemmas = set(lemmatizer.lemmatize(w) for w in table_words)
        score = 0
        score += 1.5*sum(1 for w in table_words if w in nl_words)
        score += 1.0*len(table_lemmas & nl_lemmas)

        for col in cols.keys():
            col_words = col.lower().split('_')
            col_lemmas = set(lemmatizer.lemmatize(w) for w in col_words)
            score += 0.5*sum(1 for w in col_words if w in nl_words)
            score += 0.5*len(col_lemmas & nl_lemmas)

        if score > 0:
            table_scores.append((score, table, cols))

    # Sort tables by score descending
    table_scores.sort(reverse=True, key=lambda x: x[0])

    # Select tables until schema token budget is met
    selected = {}
    tokens_used = 0
    for _, table, cols in table_scores:
        schema_text = schema_to_prompt_subset({table: cols})  # render as in prompt
        schema_tokens = tokenizer.tokenize(schema_text)
        total_tokens = len(schema_tokens)

        if tokens_used + total_tokens <= max_model_tokens:
            selected[table] = cols
            tokens_used += total_tokens
        else:
            break


    return selected




# --- Step 2: Convert relevant subset into a short text ---
def schema_to_prompt_subset(schema_subset):
    lines = []
    for table, cols in schema_subset.items():
        cols_text = ", ".join(f"{col}({typ})" if isinstance(typ,str) else col 
                              for col, typ in cols.items())
        lines.append(f"- {table}: {cols_text}")
    return "\n".join(lines)

def join_hints_to_prompt(fk_list):
    lines = ["Join hints:"]
    for left, right in fk_list:
        lines.append(f"- {left} -> {right}")
    return "\n".join(lines)

def infer_foreign_keys(schema_dict):
    fk_list = []
    table_ids = {table: [col for col in cols if col.lower() == "id"] for table, cols in schema_dict.items()}
    
    for table, cols in schema_dict.items():
        for col in cols:
            if col.lower().endswith("_id") and col.lower() != "id":
                ref_name = col.lower().replace("_id", "")
                if ref_name in table_ids:
                    fk_list.append((f"{ref_name}.id", f"{table}.{col}"))
    return fk_list
def build_prompt(nl_query, schema_dict, tokenizer, max_model_tokens=512):
    query_tokens = len(tokenizer.tokenize(nl_query))
    FIXED_PROMPT_TOKENS = len(tokenizer.tokenize(PROMPT_TEMPLATE.format(query="", schema_text="")))
    available_schema_tokens = max_model_tokens - query_tokens - FIXED_PROMPT_TOKENS
    available_schema_tokens = max(0, available_schema_tokens)

    relevant_tables = get_relevant_tables(nl_query, schema_dict, tokenizer, max_model_tokens=available_schema_tokens)
    schema_text = schema_to_prompt_subset(relevant_tables)
    prompt = PROMPT_TEMPLATE.format(
        query=nl_query,
        schema_text=schema_text
    )
    return prompt



PROMPT_TEMPLATE = """
NL Query: "{query}"

Relevant schema:
{schema_text}

SQL: <extra_id_0>
"""

class T5Dataset(Dataset):

    def __init__(self, data_folder, split, compute_stats=False):
        self.data_folder = data_folder
        self.split = split
        self.tokenizer = T5TokenizerFast.from_pretrained("t5-small")
        self.data = self.process_data(data_folder, split, self.tokenizer)
        self.compute_stats_flag = compute_stats
        if compute_stats:
            self.stats = self.compute_statistics()

    def process_data(self, data_folder, split, tokenizer):
        nl_path = os.path.join(data_folder, f'{split}.nl')
        nl_lines = load_lines(nl_path)
        if split != "test":
            sql_path = os.path.join(data_folder, f'{split}.sql')
            sql_lines = load_lines(sql_path)
        else:
            sql_lines = None

        data = []
        for i in range(len(nl_lines)):
            query=nl_lines[i].strip()
            prompt = build_prompt(query,schema_dict,tokenizer)
            enc = tokenizer(
            prompt,
            truncation=False,
            padding=False,
            return_tensors=None
            )

            if split != "test":
                sql_text = " ".join(sql_lines[i].split())
                dec = tokenizer(
                sql_text,
                truncation=False,
                padding=False,
                return_tensors=None
            )
                data.append({
                "encoder_ids": torch.tensor(enc["input_ids"], dtype=torch.long),
                "decoder_ids": torch.tensor(dec["input_ids"], dtype=torch.long),
                "nl_text": query,
                "sql_text": sql_text
                })
            else:
                data.append({
                "encoder_ids": torch.tensor(enc["input_ids"], dtype=torch.long),
                "nl_text": query
                })

        return data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        if self.split != "test":
            encoder_ids = sample["encoder_ids"]
            decoder_ids = sample["decoder_ids"]
            bos_token_id = self.tokenizer.convert_tokens_to_ids("<extra_id_0>")
            decoder_inputs = torch.cat([
             torch.tensor([bos_token_id], dtype=torch.long),
               decoder_ids[:-1]], dim=0)
            return {
                "encoder_ids": encoder_ids,
                "encoder_mask": torch.ones_like(encoder_ids),
                "decoder_inputs": decoder_inputs,
                "decoder_targets": decoder_ids,
                "initial_decoder_inputs": torch.tensor([bos_token_id]),
            }
        else:
            encoder_ids = sample["encoder_ids"]
            bos_token_id = self.tokenizer.convert_tokens_to_ids("<extra_id_0>")
            return {
                "encoder_ids": encoder_ids,
                "encoder_mask": torch.ones_like(encoder_ids),
                "initial_decoder_inputs": torch.tensor([bos_token_id]),
            }

    def compute_statistics(self):
        """
        Compute both Table 1 (before preprocessing)
        and Table 2 (after preprocessing) statistics.
        """
        import numpy as np
        # Load both train/dev raw data for comparison
        data_train = self.process_data(self.data_folder, "train", self.tokenizer)
        data_dev = self.process_data(self.data_folder, "dev", self.tokenizer)

        # ------------------
        # Table 1: Before tokenization (text-level)
        # ------------------
        stats_1 = {}
        stats_1["train_num_examples"] = len(data_train)
        stats_1["dev_num_examples"] = len(data_dev)

        stats_1["train_mean_sentence_length"] = np.mean(
            [len(d["nl_text"].split()) for d in data_train]
        )
        stats_1["dev_mean_sentence_length"] = np.mean(
            [len(d["nl_text"].split()) for d in data_dev]
        )

        stats_1["train_mean_sql_length"] = np.mean(
            [len(d["sql_text"].split()) for d in data_train]
        )
        stats_1["dev_mean_sql_length"] = np.mean(
            [len(d["sql_text"].split()) for d in data_dev]
        )

        stats_1["train_vocab_nl"] = len(
            set(word.lower() for d in data_train for word in d["nl_text"].split())
        )
        stats_1["dev_vocab_nl"] = len(
            set(word.lower() for d in data_dev for word in d["nl_text"].split())
        )

        stats_1["train_vocab_sql"] = len(
            set(word.lower() for d in data_train for word in d["sql_text"].split())
        )
        stats_1["dev_vocab_sql"] = len(
            set(word.lower() for d in data_dev for word in d["sql_text"].split())
        )

        # ------------------
        # Table 2: After tokenization (token-level)
        # ------------------
        stats_2 = {}
        stats_2["train_mean_sentence_length"] = np.mean(
            [len(d["encoder_ids"]) for d in data_train]
        )
        stats_2["dev_mean_sentence_length"] = np.mean(
            [len(d["encoder_ids"]) for d in data_dev]
        )

        stats_2["train_mean_sql_length"] = np.mean(
            [len(d["decoder_ids"]) for d in data_train]
        )
        stats_2["dev_mean_sql_length"] = np.mean(
            [len(d["decoder_ids"]) for d in data_dev]
        )

        stats_2["train_vocab_nl"] = len(
            set(tok.item() for d in data_train for tok in d["encoder_ids"])
        )
        stats_2["dev_vocab_nl"] = len(
            set(tok.item() for d in data_dev for tok in d["encoder_ids"])
        )

        stats_2["train_vocab_sql"] = len(
            set(tok.item() for d in data_train for tok in d["decoder_ids"])
        )
        stats_2["dev_vocab_sql"] = len(
            set(tok.item() for d in data_dev for tok in d["decoder_ids"])
        )

        return stats_1, stats_2
        
        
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
    encoder_ids = [b["encoder_ids"] for b in batch]
    decoder_inputs = [b["decoder_inputs"] for b in batch]
    decoder_targets = [b["decoder_targets"] for b in batch]
    initial_decoder_inputs = [b["initial_decoder_inputs"] for b in batch]
    
    encoder_ids_padded = pad_sequence(encoder_ids, batch_first=True, padding_value=0)
    encoder_mask = (encoder_ids_padded != 0).long()
    
    decoder_inputs_padded = pad_sequence(decoder_inputs, batch_first=True, padding_value=0)
    decoder_targets_padded = pad_sequence(decoder_targets, batch_first=True, padding_value=0)
    
    initial_decoder_inputs = torch.stack(initial_decoder_inputs, dim=0)
    return encoder_ids_padded, encoder_mask, decoder_inputs_padded, decoder_targets_padded, initial_decoder_inputs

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
    encoder_ids = [b["encoder_ids"] for b in batch]
    initial_decoder_inputs = [b["initial_decoder_inputs"] for b in batch]
    encoder_ids_padded = pad_sequence(encoder_ids, batch_first=True, padding_value=0)
    encoder_mask = (encoder_ids_padded != 0).long()
    initial_decoder_inputs = torch.stack(initial_decoder_inputs, dim=0)
    return encoder_ids_padded, encoder_mask, initial_decoder_inputs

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
    # TODO
    return train_x, train_y, dev_x, dev_y, test_x


# Usage:
dataset = T5Dataset(data_folder="data", split="train")
table1_stats, table2_stats = dataset.compute_statistics()

# Print results nicely
print("Table 1: Before preprocessing")
for stat_name, values in table1_stats.items():
    if isinstance(values, dict):
        print(f"{stat_name}: Train={values['Train']}, Dev={values['Dev']}")
    else:
        print(f"{stat_name}: {values}")  # for integers like number of examples

print("\nTable 2: After preprocessing")
for stat_name, values in table2_stats.items():
    if isinstance(values, dict):
        print(f"{stat_name}: Train={values['Train']}, Dev={values['Dev']}")
    else:
        print(f"{stat_name}: {values}")
