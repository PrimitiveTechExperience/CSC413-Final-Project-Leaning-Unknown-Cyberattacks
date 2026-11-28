"""Next-call prediction models for benign-only anomaly detection.

Same backbones as the window classifiers (embedding 128, two LSTM or causal
Transformer layers), but the head predicts every call in a window from the calls
before it. Trained only on a target application's benign windows, a model learns
what that application normally does; a window is scored by its mean negative
log-likelihood, so calls the model did not expect raise the score. This is the
learned counterpart of STIDE (DeepLog-style next-event prediction).

Position t receives the call at t − 1 as input (a begin-of-window token at t = 0),
so every call in the window, including the first, is predicted.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from ..data.vocab import PAD_ID
from .transformer import SinusoidalPositionalEncoding


def shift_right(tokens: torch.Tensor, bos: int) -> torch.Tensor:
    """Inputs for next-call prediction: [bos, x_0, ..., x_{T-2}]."""
    start = torch.full_like(tokens[:, :1], bos)
    return torch.cat([start, tokens[:, :-1]], dim=1)


class NextCallLSTM(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 128, hidden_size: int = 128, num_layers: int = 2,
                 dropout: float = 0.2):
        super().__init__()
        self.bos = vocab_size  # one extra embedding row; never a prediction target
        self.embedding = nn.Embedding(vocab_size + 1, embed_dim, padding_idx=PAD_ID)
        self.lstm = nn.LSTM(embed_dim, hidden_size, num_layers=num_layers,
                            dropout=dropout if num_layers > 1 else 0.0, batch_first=True)
        self.head = nn.Linear(hidden_size, vocab_size)

    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """tokens: (B, T) padded ids; lengths: (B,). Returns next-call logits (B, T, V)."""
        x = self.embedding(shift_right(tokens, self.bos))
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=tokens.size(1))
        return self.head(out)


class NextCallTransformer(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 128, num_heads: int = 4, num_layers: int = 2,
                 ff_dim: int = 256, dropout: float = 0.2, max_length: int = 200):
        super().__init__()
        self.bos = vocab_size
        self.embedding = nn.Embedding(vocab_size + 1, d_model, padding_idx=PAD_ID)
        self.pos = SinusoidalPositionalEncoding(d_model, max_length)
        layer = nn.TransformerEncoderLayer(d_model, num_heads, dim_feedforward=ff_dim, dropout=dropout,
                                           batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        inputs = shift_right(tokens, self.bos)
        T = tokens.size(1)
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=tokens.device), diagonal=1)
        pad_mask = torch.arange(T, device=tokens.device).unsqueeze(0) >= lengths.to(tokens.device).unsqueeze(1)
        h = self.encoder(self.pos(self.embedding(inputs)), mask=causal, src_key_padding_mask=pad_mask)
        return self.head(h)


def build_nextcall_model(name: str, vocab_size: int, cfg: dict, max_length: int) -> nn.Module:
    """``name`` is "lstm" or "transformer"; ``cfg`` is the ``model`` config block."""
    if name == "lstm":
        return NextCallLSTM(vocab_size, cfg["embed_dim"], cfg["lstm"]["hidden_size"], cfg["lstm"]["num_layers"],
                            cfg["dropout"])
    if name == "transformer":
        return NextCallTransformer(vocab_size, cfg["embed_dim"], cfg["transformer"]["num_heads"],
                                   cfg["transformer"]["num_layers"], cfg["transformer"]["ff_dim"], cfg["dropout"],
                                   max_length)
    raise ValueError(f"Unknown model {name!r}")


def call_nll(logits: torch.Tensor, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Negative log-likelihood of each real call, (B, T); padding positions are 0."""
    nll = F.cross_entropy(logits.transpose(1, 2), tokens, reduction="none")
    keep = torch.arange(tokens.size(1), device=tokens.device).unsqueeze(0) < lengths.to(tokens.device).unsqueeze(1)
    return nll * keep
