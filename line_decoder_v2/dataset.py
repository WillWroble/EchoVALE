"""Score-weighted (clip, line) pair dataset for decoder training.

Loads clip_line_table.csv, filters pairs above --min_score threshold,
samples proportional to score. Delegates all video loading to
VideoDataset from Echo_JEPA (same loader as video_pretraining_v3).
"""

import csv
import os
import re
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import AutoTokenizer

from src.datasets.video_dataset import VideoDataset

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1, 1)


class ClipTransform:
    def __init__(self, resolution=224):
        self.resolution = resolution

    def __call__(self, buffer):
        x = torch.from_numpy(buffer).permute(0, 3, 1, 2).float() / 255.0
        x = F.interpolate(x, size=(self.resolution, self.resolution),
                          mode='bilinear', align_corners=False)
        x = x.permute(1, 0, 2, 3)
        return (x - MEAN) / STD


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
            for l in open(path) if l.strip() and not l.startswith('#')]


class PairDataset(Dataset):

    def __init__(self, csv_path, h5_path, line_filters, min_score,
                 manifest=None, frames_per_clip=16, frame_step=2,
                 resolution=224, max_len=32, epoch_size=1024000):
        super().__init__()
        self.epoch_size = epoch_size

        # ---- study lines from h5 ----------------------------------------
        filters = load_filters(line_filters)
        keep = (lambda l: not any(p.search(l) for p in filters)) if filters else (lambda _: True)

        keep_sids = None
        if manifest:
            keep_sids = set(open(manifest).read().split())

        study_lines = {}
        with h5py.File(h5_path, 'r') as f:
            for sid_raw in f.keys():
                sid = str(int(float(sid_raw)))
                if keep_sids and sid not in keep_sids:
                    continue
                raw = [x.decode() if isinstance(x, bytes) else x
                       for x in f[sid_raw][()]]
                lines = merge_soft_wraps(raw)
                lines = [l.lstrip('\u2022 ').strip() for l in lines]
                lines = [l for l in lines if keep(l)]
                if lines:
                    study_lines[sid] = lines

        # ---- pairs from CSV ---------------------------------------------
        video_paths = []
        line_texts = []
        scores = []

        with open(csv_path) as f:
            for row in csv.reader(f):
                sid = row[0]
                if sid not in study_lines:
                    continue
                vid = row[1]
                probs = [float(x) for x in row[2:]]
                lines = study_lines[sid]
                for li, p in enumerate(probs):
                    if p >= min_score and li < len(lines):
                        video_paths.append(vid)
                        line_texts.append(lines[li])
                        scores.append(p)

        self.video_paths = video_paths
        self.line_texts = line_texts
        scores = np.array(scores, dtype=np.float64)
        scores /= scores.sum()
        self.cum_weights = np.cumsum(scores)

        # ---- VideoDataset for clip loading --------------------------------
        rank = int(os.environ.get('LOCAL_RANK', os.environ.get('RANK', 0)))
        manifest_tag = Path(manifest).stem if manifest else 'all'
        video_csv = Path(csv_path).parent / f'_pair_videos_{manifest_tag}_r{rank}.csv'
        unique_vids = sorted(set(video_paths))
        with open(video_csv, 'w') as f:
            for vid in unique_vids:
                f.write(f'{vid} 0\n')

        self.video_dataset = VideoDataset(
            [str(video_csv)], transform=ClipTransform(resolution),
            frames_per_clip=frames_per_clip, frame_step=frame_step,
            num_clips=1, random_clip_sampling=True,
        )
        self.path_to_vidx = {p: i for i, p in
                             enumerate(self.video_dataset.samples)}

        # ---- pre-tokenize ------------------------------------------------
        self.tokenizer = AutoTokenizer.from_pretrained(
            'michiyasunaga/BioLinkBERT-large')
        unique_lines = sorted(set(line_texts))
        self.token_cache = {}
        for line in unique_lines:
            enc = self.tokenizer(
                line, max_length=max_len, truncation=True,
                padding='max_length', return_tensors='np')
            self.token_cache[line] = (
                enc['input_ids'][0].astype(np.int64),
                enc['attention_mask'][0].astype(np.int64),
            )

        print(f'PairDataset: {len(self.video_paths):,} pairs, '
              f'{len(unique_lines):,} unique lines, '
              f'{len(unique_vids):,} videos, '
              f'{len(study_lines):,} studies', flush=True)

    def __len__(self):
        return self.epoch_size

    def __getitem__(self, idx):
        for _ in range(10):
            try:
                pair_idx = np.searchsorted(
                    self.cum_weights, np.random.random())
                pair_idx = min(pair_idx, len(self.video_paths) - 1)

                vidx = self.path_to_vidx[self.video_paths[pair_idx]]
                buffer_list, _, _ = self.video_dataset[vidx]
                clip = buffer_list[0]

                ids, mask = self.token_cache[self.line_texts[pair_idx]]
                input_ids = torch.from_numpy(ids)
                attn_mask = torch.from_numpy(mask)

                decoder_input = input_ids[:-1]
                labels = input_ids[1:].clone()
                labels[attn_mask[1:] == 0] = -100

                return clip, decoder_input, labels
            except Exception:
                continue

        # fallback: zero sample, ignored by loss
        T = list(self.token_cache.values())[0][0].shape[0] - 1
        C, F, H, W = 3, 16, 224, 224
        return (torch.zeros(C, F, H, W),
                torch.zeros(T, dtype=torch.long),
                torch.full((T,), -100, dtype=torch.long))
