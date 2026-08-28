"""Generate captions for random val clips with full study reports.

Samples clips uniformly from val studies (not weighted by pair score),
generates captions, and shows the full study report for context.

Usage:
    python -u generate.py \
        --checkpoint results/v5/best.pt \
        --encoder_checkpoint .../echojepa_vitl_mimic_bch_cooldown/latest.pt \
        --v3_checkpoint .../results/v3/best.pt \
        --clip_line_csv clip_line_table.csv \
        --h5_path .../study_findings.h5 \
        --line_filters .../ignore_patterns.txt \
        --val_manifest .../platon_val_modern.txt \
        --n_samples 20
"""

import argparse
import csv
import re
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from src.models.vision_transformer import vit_large
from src.models.attentive_pooler import AttentivePooler
from src.hub.backbones import _clean_backbone_key

from model import CausalDecoder
from dataset import load_clip_cv2, clip_transform, merge_soft_wraps, load_filters


def load_frozen_encoder(checkpoint, device):
    encoder = vit_large(
        img_size=(224, 224), patch_size=16, num_frames=16,
        tubelet_size=2, use_rope=True, use_sdpa=True, uniform_power=True,
    )
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
    state = ckpt.get('target_encoder') or ckpt.get('encoder')
    state = _clean_backbone_key(state)
    encoder.load_state_dict(state, strict=False)
    encoder.to(device).eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    return encoder


def load_frozen_pooler(v3_checkpoint, device):
    pooler = AttentivePooler(
        num_queries=1, embed_dim=1024, num_heads=16, depth=4,
    )
    ckpt = torch.load(v3_checkpoint, map_location='cpu', weights_only=False)
    state = {k.replace('module.', ''): v for k, v in ckpt['pooler'].items()}
    pooler.load_state_dict(state)
    pooler.to(device).eval()
    for p in pooler.parameters():
        p.requires_grad_(False)
    return pooler


@torch.no_grad()
def get_visual_tokens(encoder, pooler, clips):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        patches = encoder(clips)
        for blk in pooler.blocks:
            patches = blk(patches)
    return patches


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--encoder_checkpoint', required=True)
    p.add_argument('--v3_checkpoint', required=True)
    p.add_argument('--clip_line_csv', required=True)
    p.add_argument('--h5_path', required=True)
    p.add_argument('--line_filters', default=None)
    p.add_argument('--val_manifest', required=True)
    p.add_argument('--n_samples', type=int, default=20)
    p.add_argument('--eos_bias', type=float, default=0.0)
    p.add_argument('--repeat_penalty', type=float, default=1.0)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()

    device = torch.device('cuda')
    np.random.seed(args.seed)

    # ---- Load models -----------------------------------------------------
    print('Loading encoder...', flush=True)
    encoder = load_frozen_encoder(args.encoder_checkpoint, device)

    print('Loading pooler...', flush=True)
    pooler = load_frozen_pooler(args.v3_checkpoint, device)

    print('Loading decoder...', flush=True)
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    ckpt_args = ckpt.get('args', {})
    tokenizer = AutoTokenizer.from_pretrained(
        ckpt_args.get('tokenizer_name', 'michiyasunaga/BioLinkBERT-large'))

    decoder = CausalDecoder(
        vocab_size=tokenizer.vocab_size,
        dim=ckpt_args.get('dim', 1024),
        visual_dim=1024,
        n_heads=ckpt_args.get('n_heads', 16),
        n_layers=ckpt_args.get('n_layers', 6),
        max_len=ckpt_args.get('max_len', 32),
    ).to(device)
    decoder.load_state_dict(ckpt['decoder'])
    decoder.eval()
    print(f'Loaded epoch {ckpt.get("epoch", "?")}', flush=True)

    # ---- Load study lines from h5 ----------------------------------------
    import h5py
    filters = load_filters(args.line_filters)
    keep = (lambda l: not any(pat.search(l) for pat in filters)) if filters else (lambda _: True)

    val_sids = set(open(args.val_manifest).read().split())

    study_lines = {}
    with h5py.File(args.h5_path, 'r') as f:
        for sid_raw in f.keys():
            sid = str(int(float(sid_raw)))
            if sid not in val_sids:
                continue
            raw = [x.decode() if isinstance(x, bytes) else x
                   for x in f[sid_raw][()]]
            lines = merge_soft_wraps(raw)
            lines = [l.lstrip('\u2022 ').strip() for l in lines]
            lines = [l for l in lines if keep(l)]
            if lines:
                study_lines[sid] = lines

    # ---- Collect val clips from CSV --------------------------------------
    print('Loading clip paths...', flush=True)
    val_clips = []  # (study_id, video_path)
    seen = set()
    with open(args.clip_line_csv) as f:
        for row in csv.reader(f):
            sid = row[0]
            vid = row[1]
            if sid in study_lines and vid not in seen:
                val_clips.append((sid, vid))
                seen.add(vid)

    print(f'{len(val_clips):,} val clips from {len(study_lines):,} studies',
          flush=True)

    # ---- Sample and generate ---------------------------------------------
    indices = np.random.choice(len(val_clips), args.n_samples, replace=False)

    for i, idx in enumerate(indices):
        sid, avi_path = val_clips[idx]

        try:
            buffer = load_clip_cv2(avi_path)
            clip = clip_transform(buffer).unsqueeze(0).to(device)
        except Exception as e:
            print(f'\n{"="*80}')
            print(f'SAMPLE {i+1}/{args.n_samples} — FAILED TO LOAD')
            print(f'  clip: {avi_path}')
            print(f'  error: {e}')
            continue

        visual = get_visual_tokens(encoder, pooler, clip)

        bos = tokenizer.cls_token_id or tokenizer.bos_token_id
        eos = tokenizer.sep_token_id or tokenizer.eos_token_id
        gen_ids = decoder.generate(
            visual, bos_id=bos, eos_id=eos,
            eos_bias=args.eos_bias, repeat_penalty=args.repeat_penalty)
        generated = tokenizer.decode(gen_ids[0], skip_special_tokens=True)

        print(f'\n{"="*80}')
        print(f'SAMPLE {i+1}/{args.n_samples}')
        print(f'  clip:      {avi_path}')
        print(f'  study:     {sid}')
        print(f'  generated: {generated}')
        print(f'  --- full report ({len(study_lines[sid])} lines) ---')
        for li, line in enumerate(study_lines[sid]):
            print(f'    {li:2d}: {line}')

    print(f'\n{"="*80}')
    print('Done.', flush=True)


if __name__ == '__main__':
    main()
