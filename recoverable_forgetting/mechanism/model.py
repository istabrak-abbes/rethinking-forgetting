"""A deliberately tiny transformer LM (a few thousand parameters).

Small enough that per-(input, output) parameter gradients -- hence the exact
NTK -- can be formed for every probe and training point on CPU.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyLM(nn.Module):
    def __init__(self, vocab: int = 24, d_model: int = 16, n_heads: int = 2,
                 seq_len: int = 8, mlp_mult: int = 4, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.vocab = vocab
        self.d_model = d_model
        self.seq_len = seq_len
        self.tok = nn.Embedding(vocab, d_model)
        self.pos = nn.Embedding(seq_len, d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * mlp_mult),
            nn.GELU(),
            nn.Linear(d_model * mlp_mult, d_model),
        )
        self.head = nn.Linear(d_model, vocab)
        # deterministic init for reproducibility across seeds
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p, generator=g)
            else:
                nn.init.zeros_(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, L] token ids -> logits at the final position [B, vocab]."""
        B, L = x.shape
        pos = torch.arange(L, device=x.device).unsqueeze(0).expand(B, L)
        h = self.tok(x) + self.pos(pos)
        mask = torch.triu(torch.ones(L, L, device=x.device), diagonal=1).bool()
        a, _ = self.attn(self.ln1(h), self.ln1(h), self.ln1(h), attn_mask=mask)
        h = h + a
        h = h + self.mlp(self.ln2(h))
        return self.head(h[:, -1])  # predict next token from last position

    def logprob(self, x: torch.Tensor, y: int) -> torch.Tensor:
        return F.log_softmax(self.forward(x), dim=-1)[0, y]
