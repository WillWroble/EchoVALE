"""Causal transformer decoder for clip-level echo captioning.

512d × 6 layers × 8 heads ≈ 44M params. Cross-attends to frozen
1568 × 1024 post-SA pooler tokens from video_pretraining_v3.
"""

import torch
import torch.nn as nn


class DecoderLayer(nn.Module):

    def __init__(self, dim, visual_dim, n_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.sa_norm = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(
            dim, n_heads, dropout=dropout, batch_first=True,
        )
        self.ca_norm = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(
            dim, n_heads, kdim=visual_dim, vdim=visual_dim,
            dropout=dropout, batch_first=True,
        )
        self.ff_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x, visual):
        h = self.sa_norm(x)
        #x = x + self.self_attn(h, h, h, is_causal=True)[0]
        mask = torch.nn.Transformer.generate_square_subsequent_mask(
        h.size(1), device=h.device)
        x = x + self.self_attn(h, h, h, attn_mask=mask, is_causal=True)[0]
        h = self.ca_norm(x)
        x = x + self.cross_attn(h, visual, visual)[0]
        x = x + self.ffn(self.ff_norm(x))
        return x


class CausalDecoder(nn.Module):

    def __init__(self, vocab_size, dim=512, visual_dim=1024, n_heads=8,
                 n_layers=6, ff_mult=4, max_len=32, dropout=0.1):
        super().__init__()
        self.max_len = max_len
        self.token_emb = nn.Embedding(vocab_size, dim)
        self.pos_emb = nn.Embedding(max_len, dim)
        self.emb_drop = nn.Dropout(dropout)
        self.visual_norm = nn.LayerNorm(visual_dim)
        self.layers = nn.ModuleList([
            DecoderLayer(dim, visual_dim, n_heads, dim * ff_mult, dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.lm_head.weight = self.token_emb.weight  # tied
        nn.init.normal_(self.token_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)

    def forward(self, input_ids, visual_tokens):
        """
        input_ids:      (B, T) long
        visual_tokens:  (B, 1568, 1024) from frozen pooler SA blocks
        returns:        (B, T, vocab_size) logits
        """
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device)
        x = self.emb_drop(self.token_emb(input_ids) + self.pos_emb(pos))
        visual = self.visual_norm(visual_tokens)
        for layer in self.layers:
            x = layer(x, visual)
        return self.lm_head(self.norm(x))
    @torch.no_grad()
    def generate(self, visual_tokens, bos_id, eos_id, max_len=None,
                 eos_bias=0.0, repeat_penalty=1.0):
        """Greedy autoregressive generation.
        eos_bias: additive boost to [SEP] logit (higher = stop sooner)
        repeat_penalty: divide logits of already-generated tokens (>1 = less repetition)
        """
        max_len = max_len or self.max_len
        B = visual_tokens.shape[0]
        ids = torch.full((B, 1), bos_id, dtype=torch.long,
                         device=visual_tokens.device)
        for _ in range(max_len - 1):
            logits = self(ids, visual_tokens)[:, -1]

            if eos_bias != 0.0:
                logits[:, eos_id] += eos_bias

            if repeat_penalty != 1.0:
                for b in range(B):
                    seen = ids[b].unique()
                    logits[b, seen] /= repeat_penalty

            next_id = logits.argmax(dim=-1, keepdim=True)
            ids = torch.cat([ids, next_id], dim=1)
            if (next_id == eos_id).all():
                break
        return ids
