"""Clip→Line retrieval evaluation for clip encoder embeddings.

Randomly samples N clips from val, scores against full val line vocabulary,
reports Recall@K and median rank.

Usage:
    python -u retrieval_eval.py \
        --embeddings .../clip_encoder_4x1024.npz \
        --v3_checkpoint results/v3/best.pt \
        --val_manifest .../manifests/platon_val.txt \
        --h5_dir .../line_tokenizer/data \
        --output_dir results/retrieval/v3 \
        --n_clips 10000
"""

import argparse
import json
import re
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import h5py
from transformers import AutoTokenizer

import sys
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


def load_scoring_models(v3_ckpt, device):
    v3 = torch.load(v3_ckpt, map_location='cpu', weights_only=False)

    video_proj = nn.Sequential(
        nn.LayerNorm(1024),
        nn.Linear(1024, 4096),
        nn.GELU(),
        nn.Linear(4096, 1024),
    )
    vp_state = {k.replace('module.', ''): v for k, v in v3['v_proj'].items()}
    video_proj.load_state_dict(vp_state)
    video_proj.to(device).eval()

    line_encoder = LineEncoder()
    le_state = {k.replace('module.', ''): v for k, v in v3['encoder'].items()}
    line_encoder.load_state_dict(le_state)
    line_encoder.to(device).eval()

    scale = v3['logit_scale'].to(device).exp().clamp(max=100.0).item()

    print(f"  scale: {scale:.1f} (temp={1.0/scale:.4f})", flush=True)
    return video_proj, line_encoder, scale


def load_val_lines(h5_dir, val_sids, line_filters=None):
    if line_filters:
        patterns = [re.compile(l.strip(), re.IGNORECASE) for l in open(line_filters)
                    if l.strip() and not l.startswith("#")]
    else:
        patterns = []

    def keep(line):
        return not any(p.search(line) for p in patterns)

    study_lines = {}
    val_set = set(val_sids)
    h5_path = f"{h5_dir}/study_findings.h5"
    with h5py.File(h5_path, "r") as f:
        for key in f.keys():
            sid = str(int(float(key)))
            if sid not in val_set:
                continue
            raw = [x.decode("utf-8") if isinstance(x, bytes) else x
                   for x in f[key][()]]
            raw = merge_soft_wraps(raw)
            raw = [l.lstrip("\u2022 ").strip() for l in raw]
            lines = [l for l in raw if keep(l)]
            if lines:
                study_lines[sid] = lines

    return study_lines


def recall_at_k(ranks, k):
    return (ranks < k).float().mean().item()


def median_rank(ranks):
    return ranks.median().item() + 1


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--embeddings", required=True)
    p.add_argument("--v3_checkpoint", required=True)
    p.add_argument("--val_manifest", required=True)
    p.add_argument("--h5_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--line_filters", default=None)
    p.add_argument("--n_clips", type=int, default=10000)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    device = torch.device(args.device)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Load val manifest
    val_sids = [str(int(float(x)))
                for x in Path(args.val_manifest).read_text().split()]

    # Load lines from ALL val studies
    print("Loading val lines...", flush=True)
    study_lines = load_val_lines(args.h5_dir, val_sids, args.line_filters)
    print(f"  {len(study_lines)} val studies with lines", flush=True)

    # Build unique line vocabulary
    line_to_idx = {}
    all_lines = []
    study_to_line_ids = defaultdict(set)

    for sid, lines in study_lines.items():
        for line in lines:
            if line not in line_to_idx:
                line_to_idx[line] = len(all_lines)
                all_lines.append(line)
            study_to_line_ids[sid].add(line_to_idx[line])

    N_lines = len(all_lines)
    print(f"  {N_lines} unique lines", flush=True)

    # Load embeddings
    print("Loading embeddings...", flush=True)
    data = np.load(args.embeddings, allow_pickle=True)
    all_embs = data['embeddings'].astype(np.float32)
    all_sids = data['study_ids'].astype(str)
    print(f"  {len(all_embs)} total clips", flush=True)

    # Filter to val studies that have lines
    valid_sids = set(study_lines.keys())
    val_mask = np.array([s in valid_sids for s in all_sids])
    embs = all_embs[val_mask]
    sids = all_sids[val_mask]
    print(f"  {len(embs)} val clips from {len(np.unique(sids))} studies", flush=True)

    # Random sample of clips
    np.random.seed(42)
    if len(embs) > args.n_clips:
        idx = np.random.choice(len(embs), args.n_clips, replace=False)
        embs = embs[idx]
        sids = sids[idx]
    N_clips = len(embs)
    print(f"  Sampled {N_clips} clips from {len(np.unique(sids))} studies", flush=True)

    # Load scoring models
    print("Loading models...", flush=True)
    video_proj, line_encoder, scale = load_scoring_models(args.v3_checkpoint, device)

    # Project + normalize clip embeddings
    print("Projecting clip embeddings...", flush=True)
    clip_embs_list = []
    batch_sz = 512
    for i in range(0, N_clips, batch_sz):
        batch = torch.from_numpy(embs[i:i+batch_sz]).to(device)
        proj = video_proj(batch)
        clip_embs_list.append(F.normalize(proj.float(), dim=-1).cpu())
    clip_embs = torch.cat(clip_embs_list, dim=0)
    print(f"  {N_clips} clips projected", flush=True)

    # Encode lines
    print("Encoding lines...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained("michiyasunaga/BioLinkBERT-large")
    line_embs_list = []
    for i in range(0, N_lines, batch_sz):
        batch_lines = all_lines[i:i+batch_sz]
        tokens = tokenizer(batch_lines, padding="max_length", truncation=True,
                           max_length=128, return_tensors="pt")
        ids = tokens.input_ids.to(device)
        masks = tokens.attention_mask.to(device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            le = line_encoder(ids, masks)
        line_embs_list.append(F.normalize(le.float(), dim=-1).cpu())
    line_embs = torch.cat(line_embs_list, dim=0)
    print(f"  {N_lines} lines encoded", flush=True)

    # Ground truth: clip_idx → set of positive line indices
    clip_to_pos = [study_to_line_ids.get(sids[i], set()) for i in range(N_clips)]

    # Compute clip→line retrieval
    print("Computing clip→line retrieval...", flush=True)
    chunk_sz = 256
    clip_ranks = []
    for i in range(0, N_clips, chunk_sz):
        c = clip_embs[i:i+chunk_sz]
        sims = (c @ line_embs.T) * scale
        sorted_idx = sims.argsort(dim=1, descending=True)
        for j in range(len(c)):
            pos = clip_to_pos[i + j]
            if not pos:
                continue
            ranks_j = torch.tensor([(sorted_idx[j] == lid).nonzero(as_tuple=True)[0].item()
                                    for lid in pos])
            clip_ranks.append(ranks_j.min().item())
        if (i + chunk_sz) % 2000 < chunk_sz:
            print(f"  {min(i+chunk_sz, N_clips)}/{N_clips}", flush=True)

    
    clip_ranks = torch.tensor(clip_ranks, dtype=torch.float32)

    # Per-line hit tracking at R@10
    print("Computing per-line hit rates...", flush=True)
    line_hits = defaultdict(int)    # line_idx → times it appeared in top 10
    line_total = defaultdict(int)   # line_idx → times it was a positive
    line_pred = defaultdict(int)    # line_idx → times it appeared in ANY clip's top K
    line_correct = defaultdict(int) # line_idx → times it appeared in top K AND was a positive
    
    for i in range(0, N_clips, chunk_sz):
        c = clip_embs[i:i+chunk_sz]
        sims = (c @ line_embs.T) * scale
        top10 = sims.argsort(dim=1, descending=True)[:, :10]
        for j in range(len(c)):
            pos = clip_to_pos[i + j]
            if not pos:
                continue
            top10_set = set(top10[j].tolist())
            for lid in top10[j].tolist():
                line_pred[lid] += 1
                if lid in pos:
                    line_correct[lid] += 1
            for lid in pos:
                line_total[lid] += 1
                if lid in top10_set:
                    line_hits[lid] += 1

    # Print top retrieved lines
    hit_rates = [(lid, line_hits[lid] / line_total[lid], line_hits[lid], line_total[lid])
                 for lid in line_total if line_total[lid] >= 5]
    hit_rates.sort(key=lambda x: -x[1])

    print(f"\nTop 30 most retrievable lines (min 5 appearances):")
    for lid, rate, hits, total in hit_rates[:30]:
        print(f"  {rate:.3f} ({hits:>4d}/{total:>4d})  {all_lines[lid][:70]}")

    print(f"\nBottom 30 least retrievable lines (min 5 appearances):")
    for lid, rate, hits, total in hit_rates[-30:]:
        print(f"  {rate:.3f} ({hits:>4d}/{total:>4d})  {all_lines[lid][:70]}")
    
    
    # Precision per line
    prec_rates = [(lid, line_correct[lid] / line_pred[lid], line_correct[lid], line_pred[lid])
                  for lid in line_pred if line_pred[lid] >= 5]
    prec_rates.sort(key=lambda x: -x[1])

    print(f"\nTop 30 highest precision lines at R@10 (min 5 predictions):")
    for lid, rate, correct, total in prec_rates[:30]:
        print(f"  {rate:.3f} ({correct:>4d}/{total:>4d})  {all_lines[lid][:70]}")

    print(f"\nBottom 30 lowest precision lines at R@10 (min 5 predictions):")
    for lid, rate, correct, total in prec_rates[-30:]:
        print(f"  {rate:.3f} ({correct:>4d}/{total:>4d})  {all_lines[lid][:70]}")
    
    
    # Report
    print(f"\n{'='*60}")
    print(f"Clip → Line Retrieval ({N_clips} clips, {N_lines} lines)")
    print(f"{'='*60}")
    for k in [1, 5, 10, 50]:
        print(f"  R@{k:<4d} {recall_at_k(clip_ranks, k):.4f}")
    print(f"  MedR   {median_rank(clip_ranks):.0f}")

    # Save
    results = {
        "n_clips": N_clips,
        "n_lines": N_lines,
        "n_studies": int(len(np.unique(sids))),
        "clip_to_line": {
            f"R@{k}": recall_at_k(clip_ranks, k) for k in [1, 5, 10, 50]
        },
        "clip_to_line_medR": median_rank(clip_ranks),
    }
    with open(out / "retrieval_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out / 'retrieval_results.json'}")


if __name__ == "__main__":
    main()
