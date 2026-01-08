import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_position_encoding(seq_len, dim, device):
    position = torch.arange(seq_len, dtype=torch.float, device=device).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, dim, 2, device=device).float() * (-math.log(10000.0) / dim))
    pe = torch.zeros(seq_len, dim, device=device)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


class CuisineClassifier_Transformer(nn.Module):
    def __init__(
        self,
        vocab_size,
        num_classes,
        embedding_dim = 256,
        hidden_dim = 256,
        num_heads = 4,
        num_layers = 2,
        dropout_rate: float = 0.1,
        max_length = 128,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim,
            dropout=dropout_rate,
            batch_first=True,
            activation='gelu'
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(embedding_dim, num_classes)
        self.max_length = max_length

        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.normal_(self.embedding.weight, mean=0, std=0.02)
        nn.init.zeros_(self.classifier.bias)
        nn.init.xavier_uniform_(self.classifier.weight)

    def forward(self, input_ids, attention_mask):
        batch_size, seq_len = input_ids.size()
        device = input_ids.device

        embeddings = self.embedding(input_ids)
        pos_encoding = sinusoidal_position_encoding(seq_len, embeddings.size(-1), device)
        embeddings = embeddings + pos_encoding.unsqueeze(0)

        key_padding_mask = attention_mask == 0
        encoded = self.encoder(embeddings, src_key_padding_mask=key_padding_mask)

        mask = attention_mask.unsqueeze(-1)
        summed = (encoded * mask).sum(dim=1)
        lengths = mask.sum(dim=1).clamp(min=1)
        pooled = summed / lengths

        logits = self.classifier(self.dropout(pooled))
        return logits

