"""Build clip→line probability table from v3 checkpoint + clip npz.

For each video (4 subclips averaged), scores against its study's report lines
using trained v3 video_proj + line encoder. Outputs wide-format CSV:
    study_id, video_path, p0, p1, ..., pN
where probabilities are in h5 line order after merge_soft_wraps + filtering.

Usage:
    python -u build_clip_line_table.py \
        --npz .../clip_encoder_v3_best_4x1024.npz \
        --checkpoint .../results/v3/best.pt \
        --h5_path .../line_tokenizer/data/study_findings.h5 \
        --line_filters .../line_tokenizer/ignore_patterns.txt \
        --output clip_line_table.csv
"""

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

sys.path.insert(0, '/lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/line_tokenizer_v2')
from model_SA import LineEncoder


def merge_soft_wraps(lines):
    if not lines:
        return []
    merged = [lines[0]]
    for line in lines[1:]:
        prev = merged[-1]
        if line[0].islower() or prev.endswith('-'):
            sep = '' if prev.endswith('-') else ' '
            merged[-1] = prev.rstrip('-') + sep + line
        else:
            merged.append(line)
    return merged


def load_filters(path):
    if not path:
        return []
    return [re.compile(l.strip(), re.IGNORECASE)
            for l in open(path) if l.strip() and not l.startswith("#")]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--npz", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--h5_path", required=True)
    p.add_argument("--line_filters", default=None)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--output", required=True)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- Load checkpoint -------------------------------------------------
    print("Loading checkpoint...", flush=True)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)

    video_proj = nn.Sequential(
        nn.LayerNorm(1024),
        nn.Linear(1024, 4096),
        nn.GELU(),
        nn.Linear(4096, 1024),
    )
    vp_state = {k.replace("module.", ""): v for k, v in ckpt["v_proj"].items()}
    video_proj.load_state_dict(vp_state)
    video_proj.to(device).eval()

    line_encoder = LineEncoder()
    le_state = {k.replace("module.", ""): v for k, v in ckpt["encoder"].items()}
    line_encoder.load_state_dict(le_state)
    line_encoder.to(device).eval()

    logit_scale = ckpt["logit_scale"]
    if isinstance(logit_scale, torch.Tensor):
        scale = logit_scale.exp().clamp(max=100.0).item()
    else:
        scale = float(logit_scale)
    print(f"  temperature: {1/scale:.4f}  scale: {scale:.2f}", flush=True)

    # ---- Load clip npz, average subclips per video -----------------------
    print("Loading clip embeddings...", flush=True)
    data = np.load(args.npz, allow_pickle=True)
    raw_embs = data["embeddings"].astype(np.float32)
    raw_sids = data["study_ids"].astype(str)
    raw_vids = data["video_ids"].astype(str)

    video_clips = defaultdict(list)
    for i in range(len(raw_embs)):
        sid = str(int(float(raw_sids[i])))
        video_clips[(sid, raw_vids[i])].append(raw_embs[i])

    video_embs = {}
    for key, clips in video_clips.items():
        video_embs[key] = np.mean(clips, axis=0)

    all_sids = set(k[0] for k in video_embs)
    print(f"  {len(video_embs):,} videos, {len(all_sids):,} studies", flush=True)

    # ---- Load study lines from h5 ----------------------------------------
    print("Loading study lines...", flush=True)
    filters = load_filters(args.line_filters)
    keep = (lambda l: not any(pat.search(l) for pat in filters)) if filters else (lambda _: True)

    study_lines = {}
    with h5py.File(args.h5_path, "r") as f:
        for sid_raw in f.keys():
            sid = str(int(float(sid_raw)))
            if sid not in all_sids:
                continue
            raw = [x.decode("utf-8") if isinstance(x, bytes) else x
                   for x in f[sid_raw][()]]
            lines = merge_soft_wraps(raw)
            lines = [l.lstrip("\u2022 ").strip() for l in lines]
            lines = [l for l in lines if keep(l)]
            if lines:
                study_lines[sid] = lines

    shared = all_sids & set(study_lines.keys())
    print(f"  {len(study_lines):,} studies with lines, {len(shared):,} overlap", flush=True)

    # ---- Encode unique lines once ----------------------------------------
    print("Encoding unique lines...", flush=True)
    unique_lines = sorted(set(l for sid in shared for l in study_lines[sid]))
    line_to_idx = {l: i for i, l in enumerate(unique_lines)}
    print(f"  {len(unique_lines):,} unique lines", flush=True)

    tokenizer = AutoTokenizer.from_pretrained("michiyasunaga/BioLinkBERT-large")
    line_emb_list = []

    with torch.no_grad():
        for i in range(0, len(unique_lines), args.batch_size):
            batch = unique_lines[i:i + args.batch_size]
            enc = tokenizer(batch, padding="max_length", truncation=True,
                            max_length=128, return_tensors="pt")
            ids = enc["input_ids"].to(device)
            masks = enc["attention_mask"].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                emb = line_encoder(ids, masks)
            line_emb_list.append(emb.float().cpu())
            if (i // args.batch_size + 1) % 100 == 0:
                print(f"    {i + len(batch):,}/{len(unique_lines):,}", flush=True)

    all_line_embs = F.normalize(torch.cat(line_emb_list), dim=-1).numpy()
    print(f"  line embeddings: {all_line_embs.shape}", flush=True)

    # ---- Project video embeddings ----------------------------------------
    print("Projecting video embeddings...", flush=True)
    vid_keys = sorted(k for k in video_embs if k[0] in shared)
    vid_array = np.stack([video_embs[k] for k in vid_keys])

    proj_chunks = []
    chunk_size = 50000
    with torch.no_grad():
        for i in range(0, len(vid_array), chunk_size):
            chunk = torch.from_numpy(vid_array[i:i + chunk_size]).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = video_proj(chunk)
            proj_chunks.append(F.normalize(out.float(), dim=-1).cpu().numpy())

    vid_proj = np.concatenate(proj_chunks)
    vid_proj_map = {k: vid_proj[i] for i, k in enumerate(vid_keys)}
    print(f"  projected {len(vid_proj_map):,} videos", flush=True)

    # ---- Score per study, write CSV --------------------------------------
    print("Scoring...", flush=True)
    study_vids = defaultdict(list)
    for sid, vid in vid_keys:
        study_vids[sid].append((sid, vid))

    n_written = 0
    with open(args.output, "w", newline="") as f:
        writer = csv.writer(f)
        for sid in sorted(study_vids.keys()):
            lines = study_lines[sid]
            lidxs = [line_to_idx[l] for l in lines]
            L = all_line_embs[lidxs]

            for key in study_vids[sid]:
                v = vid_proj_map[key]
                scores = (v @ L.T) * scale
                scores -= scores.max()
                probs = np.exp(scores)
                probs /= probs.sum()
                writer.writerow([sid, key[1]] + [f"{p:.4f}" for p in probs])
                n_written += 1

            if n_written % 200000 == 0:
                print(f"  {n_written:,} videos", flush=True)

    print(f"Done. {n_written:,} rows -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
