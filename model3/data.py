import json
import re
from collections import Counter

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import Dataset


class CuisineDataset(Dataset):
    def __init__(self, input_ids, attention_masks, labels=None):
        self.input_ids = input_ids
        self.attention_masks = attention_masks
        if labels is not None:
            self.labels = torch.tensor(labels, dtype=torch.long)
            self.has_labels = True
        else:
            self.labels = None
            self.has_labels = False

    def __len__(self):
        return self.input_ids.shape[0]

    def __getitem__(self, idx):
        input_ids = self.input_ids[idx]
        attention_mask = self.attention_masks[idx]
        if self.has_labels:
            label = self.labels[idx]
            return input_ids, attention_mask, label
        return input_ids, attention_mask


def clean_ingredient_text(ingredients_list):
    quit_word = r"\d+\s*(cup|cups|oz|ounce|ounces|lb|pound|pounds|g|slice|slices|jar|can|bottle|dash|pinch|teaspoon|tablespoon|tsp|tbsp|quart|qt|pkg|package)s?\b"
    lianjie_word = r"[^\w\s-]"

    cleaned_ingredients = []
    for ingredient in ingredients_list:
        text = ingredient.lower()
        text = re.sub(quit_word, '', text)
        text = re.sub(lianjie_word, ' ', text)
        text = re.sub(r"\s+", ' ', text).strip()
        text = text.replace('freshly ground', '').replace('chopped', '').replace('minced', '').strip()

        if text:
            cleaned_ingredients.append(text)

    return ' '.join(cleaned_ingredients)


def build_vocabulary(texts, max_vocab_size = 15000):
    counter = Counter()
    for text in texts:
        counter.update(text.split())

    most_common = counter.most_common(max_vocab_size - 2)
    stoi = {'<pad>': 0, '<unk>': 1}
    for idx, (token, _) in enumerate(most_common, start=2):
        stoi[token] = idx
    return stoi


def encode_text(text, stoi, max_length) :
    tokens = text.split()
    token_ids = [stoi.get(token, 1) for token in tokens[:max_length]]

    attention_mask = [1] * len(token_ids)
    padding_length = max_length - len(token_ids)
    if padding_length > 0:
        token_ids += [0] * padding_length
        attention_mask += [0] * padding_length

    return {
        'input_ids': np.array(token_ids, dtype=np.int64),
        'attention_mask': np.array(attention_mask, dtype=np.int64)
    }


def create_cuisine_datasets(train_path, test_path, max_length = 128, max_vocab_size = 15000):
    with open(train_path, 'r') as f:
        train_data = json.load(f)
    with open(test_path, 'r') as f:
        test_data = json.load(f)

    train_df = pd.DataFrame(train_data)
    test_df = pd.DataFrame(test_data)

    test_ids = test_df['id'].values

    train_df['cleaned'] = train_df['ingredients'].apply(clean_ingredient_text)
    test_df['cleaned'] = test_df['ingredients'].apply(clean_ingredient_text)

    stoi = build_vocabulary(train_df['cleaned'].tolist(), max_vocab_size=max_vocab_size)

    train_encoded = [encode_text(text, stoi, max_length) for text in train_df['cleaned']]
    test_encoded = [encode_text(text, stoi, max_length) for text in test_df['cleaned']]

    train_input_ids = torch.tensor(np.stack([item['input_ids'] for item in train_encoded]), dtype=torch.long)
    train_attention_masks = torch.tensor(np.stack([item['attention_mask'] for item in train_encoded]), dtype=torch.long)
    test_input_ids = torch.tensor(np.stack([item['input_ids'] for item in test_encoded]), dtype=torch.long)
    test_attention_masks = torch.tensor(np.stack([item['attention_mask'] for item in test_encoded]), dtype=torch.long)

    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(train_df['cuisine'])

    train_dataset = CuisineDataset(train_input_ids, train_attention_masks, y_train)
    test_dataset = CuisineDataset(test_input_ids, test_attention_masks)


    return {
        'train_dataset': train_dataset,
        'test_dataset': test_dataset,
        'label_encoder': label_encoder,
        'test_ids': test_ids,
        'input_dim': len(stoi),
        'num_classes': len(label_encoder.classes_),
    }


