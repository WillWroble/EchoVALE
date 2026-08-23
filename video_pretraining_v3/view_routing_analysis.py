"""View routing analysis for v3 clip encoder.

For each view-labeled study, scores every report line against every clip,
then groups clip probabilities by echo view. Shows which views the model
attends to for each clinical finding — without any view supervision.

Usage:
    python -u view_routing_analysis.py \
        --encoder_checkpoint .../echojepa_vitl_mimic_bch_cooldown/latest.pt \
        --v3_checkpoint results/v3/best.pt \
        --view_labels .../view_labels.csv \
        --h5_dir .../line_tokenizer/data \
        --data_dir .../Echo_Internal_30k \
        --train_manifest .../manifests/platon_train.txt \
        --val_manifest .../manifests/platon_val.txt \
        --output_dir results/view_routing
"""

import argparse
import re
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import h5py
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

import src.models.vision_transformer as vit
from src.models.attentive_pooler import AttentivePooler
from encoder import load_and_sample_clips, _clean_backbone_key

import sys
sys.path.insert(0, '/lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/line_tokenizer_v2')
from model_SA import LineEncoder


VIEW_COLS = ["parasternal_long", "parasternal_short", "subxiphoid_long",
             "apical_4_chamber", "other"]
VIEW_SHORT = ["PLAX", "PSAX", "SubX", "A4C", "Other"]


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


def load_models(encoder_ckpt, v3_ckpt, device):
    # Frozen ViT-L
    encoder = vit.vit_large(
        img_size=(224, 224), patch_size=16, num_frames=16,
        tubelet_size=2, use_rope=True, use_sdpa=True, uniform_power=True,
    )
    ckpt = torch.load(encoder_ckpt, map_location='cpu', weights_only=False)
    state = ckpt.get('target_encoder') or ckpt.get('encoder')
    state = _clean_backbone_key(state)
    encoder.load_state_dict(state, strict=True)
    encoder.to(device).eval()
    for p in encoder.parameters():
        p.requires_grad_(False)

    # Load v3 checkpoint
    v3 = torch.load(v3_ckpt, map_location='cpu', weights_only=False)

    # AttentivePooler
    pooler = AttentivePooler(
        num_queries=1, embed_dim=1024, num_heads=16, depth=4,
    )
    pooler_state = {k.replace('module.', ''): v for k, v in v3['pooler'].items()}
    pooler.load_state_dict(pooler_state)
    pooler.to(device).eval()

    # video_proj
    video_proj = nn.Sequential(
        nn.LayerNorm(1024),
        nn.Linear(1024, 4096),
        nn.GELU(),
        nn.Linear(4096, 1024),
    )
    vp_state = {k.replace('module.', ''): v for k, v in v3['v_proj'].items()}
    video_proj.load_state_dict(vp_state)
    video_proj.to(device).eval()

    # LineEncoder
    line_encoder = LineEncoder()
    le_state = {k.replace('module.', ''): v for k, v in v3['encoder'].items()}
    line_encoder.load_state_dict(le_state)
    line_encoder.to(device).eval()

    # logit_scale
    logit_scale = v3['logit_scale'].to(device)
    scale = logit_scale.exp().clamp(max=100.0).item()

    print(f"  pooler: {sum(p.numel() for p in pooler.parameters()) / 1e6:.1f}M", flush=True)
    print(f"  scale: {scale:.1f} (temp={1.0/scale:.4f})", flush=True)

    return encoder, pooler, video_proj, line_encoder, scale


def build_view_lookup(view_labels_path):
    df = pd.read_csv(view_labels_path)
    lookup = {}
    for _, row in df.iterrows():
        eid = str(int(float(row["echo_id"])))
        vfname = str(row["video_filename"])
        for i, col in enumerate(VIEW_COLS):
            if col in df.columns and str(row[col]).strip().lower() == "true":
                lookup[(eid, vfname)] = VIEW_SHORT[i]
                break
    labeled_sids = set(eid for eid, _ in lookup.keys())
    return lookup, labeled_sids


def load_study_lines(h5_dir, sid, line_filters=None):
    if line_filters:
        patterns = [re.compile(l.strip(), re.IGNORECASE) for l in open(line_filters)
                    if l.strip() and not l.startswith("#")]
    else:
        patterns = []

    def keep(line):
        return not any(p.search(line) for p in patterns)

    lines = []
    h5_path = f"{h5_dir}/study_findings.h5"
    with h5py.File(h5_path, "r") as f:
        for key in f.keys():
            if str(int(float(key))) == sid:
                raw = [x.decode("utf-8") if isinstance(x, bytes) else x
                       for x in f[key][()]]
                raw = merge_soft_wraps(raw)
                raw = [l.lstrip("\u2022 ").strip() for l in raw]
                lines = [l for l in raw if keep(l)]
                break
    return lines


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--encoder_checkpoint", required=True)
    p.add_argument("--v3_checkpoint", required=True)
    p.add_argument("--view_labels", required=True)
    p.add_argument("--h5_dir", required=True)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--train_manifest", required=True)
    p.add_argument("--val_manifest", required=True)
    p.add_argument("--line_filters", default=None)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    device = torch.device(args.device)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Load models
    print("Loading models...", flush=True)
    encoder, pooler, video_proj, line_encoder, scale = load_models(
        args.encoder_checkpoint, args.v3_checkpoint, device)

    # View labels
    view_lookup, labeled_sids = build_view_lookup(args.view_labels)
    print(f"View labels: {len(view_lookup)} videos across "
          f"{len(labeled_sids)} studies", flush=True)

    # Manifests
    train_ids = set(str(int(float(x)))
                    for x in Path(args.train_manifest).read_text().split())
    val_ids = set(str(int(float(x)))
                  for x in Path(args.val_manifest).read_text().split())

    # Tokenizer for lines
    tokenizer = AutoTokenizer.from_pretrained("michiyasunaga/BioLinkBERT-large")

    # Per-line per-view accumulator: {split: {line: {view: [prob_sum, count]}}}
    view_names = VIEW_SHORT + ["Unlabeled"]
    accum = {s: defaultdict(lambda: {v: [0.0, 0] for v in view_names})
             for s in ["train", "val"]}
    line_study_counts = {s: defaultdict(int) for s in ["train", "val"]}
    study_counts = {"train": 0, "val": 0}

    # Process each view-labeled study
    data_dir = Path(args.data_dir)
    sorted_sids = sorted(labeled_sids)

    for idx, sid in enumerate(sorted_sids):
        if sid in train_ids:
            split = "train"
        elif sid in val_ids:
            split = "val"
        else:
            continue

        # Load report lines
        lines = load_study_lines(args.h5_dir, sid, args.line_filters)
        if not lines:
            continue

        # Load clips from AVIs
        study_dir = data_dir / f"{sid}_trim"
        if not study_dir.exists():
            continue

        avis = sorted(study_dir.glob("*.avi"))
        clip_list = []
        clip_views = []
        for avi in avis:
            clips = load_and_sample_clips(avi, num_clips=4)
            if clips is None:
                continue
            vfname = avi.name
            view = view_lookup.get((sid, vfname), "Unlabeled")
            for c in range(clips.shape[0]):
                clip_list.append(clips[c])
                clip_views.append(view)

        if not clip_list:
            continue

        # Encode clips: ViT-L → pooler → video_proj → normalize (batched)
        all_clip_embs = []
        batch_sz = 32
        for start in range(0, len(clip_list), batch_sz):
            batch = torch.stack(clip_list[start:start + batch_sz]).to(device)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                patches = encoder(batch)
                cls_embs = pooler(patches).squeeze(1)
                proj_embs = video_proj(cls_embs)
            all_clip_embs.append(F.normalize(proj_embs.float(), dim=-1).cpu())
        clip_embs = torch.cat(all_clip_embs, dim=0).to(device)

        # Encode lines
        tokens = tokenizer(lines, padding="max_length", truncation=True,
                           max_length=128, return_tensors="pt")
        ids = tokens.input_ids.to(device)
        masks = tokens.attention_mask.to(device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            line_embs = line_encoder(ids, masks)
        line_embs = F.normalize(line_embs.float(), dim=-1)

        # Score: [N_clips, N_lines]
        logits = (clip_embs @ line_embs.T) * scale
        probs = logits.softmax(dim=0).cpu().numpy()  # softmax over clips per line

        # Accumulate per line per view
        study_counts[split] += 1
        for li, line in enumerate(lines):
            line_study_counts[split][line] += 1
            for ci, view in enumerate(clip_views):
                accum[split][line][view][0] += probs[ci, li]
                accum[split][line][view][1] += 1

        if (idx + 1) % 20 == 0:
            print(f"  {idx + 1}/{len(sorted_sids)} studies "
                  f"(train={study_counts['train']}, val={study_counts['val']})",
                  flush=True)

    # Build output CSVs
    for split in ["train", "val"]:
        if study_counts[split] == 0:
            continue

        rows = []
        for line, views in accum[split].items():
            total = sum(views[v][0] for v in view_names)
            if total == 0:
                continue
            row = {"line": line, "n_studies": line_study_counts[split][line]}
            for v in view_names:
                row[v] = views[v][0] / total if total > 0 else 0.0
            rows.append(row)

        df = pd.DataFrame(rows, columns=["line"] + view_names + ["n_studies"])
        df = df.sort_values("line")
        csv_path = out / f"view_routing_{split}.csv"
        df.to_csv(csv_path, index=False, float_format="%.4f")
        print(f"\nSaved {csv_path} ({len(df)} lines, {study_counts[split]} studies)")

    # Print top examples
    for split in ["train", "val"]:
        csv_path = out / f"view_routing_{split}.csv"
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        print(f"\n{'='*80}")
        print(f"{split.upper()} — Top view preferences")
        print(f"{'='*80}")
        for view in VIEW_SHORT:
            top = df.nlargest(10, view)
            print(f"\n  Top 10 lines by {view} preference:")
            for _, row in top.iterrows():
                print(f"    {row[view]:.3f}  {row['line'][:70]}")


if __name__ == "__main__":
    main()
