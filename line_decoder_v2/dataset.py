"""Score-weighted (clip, line) pair dataset for decoder training.

Loads clip_line_table.csv, filters pairs above --min_score threshold,
samples proportional to score. Video loading extracted from
Echo_JEPA's VideoDataset.loadvideo_cv2 / _sample_from_cap.
"""

import csv
import os
import re
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import AutoTokenizer

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1, 1)


def load_clip_cv2(path, frames_per_clip=16, frame_step=2):
    """Load a random clip from an AVI. Matches VideoDataset._sample_from_cap
    with num_clips=1, random_clip_sampling=True."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f'cannot open {path}')

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    clip_len = frames_per_clip * frame_step

    if frame_count >= clip_len:
        end = np.random.randint(clip_len, frame_count + 1)
        start = end - clip_len
        indices = np.linspace(start, end, num=frames_per_clip)
        indices = np.clip(indices, start, end - 1).astype(np.int64)
    else:
        sample_len = min(clip_len, frame_count) - 1
        base = max(1, sample_len // frame_step)
        indices = np.linspace(0, sample_len, num=base)
        if base < frames_per_clip:
            indices = np.concatenate(
                (indices, np.ones(frames_per_clip - base) * sample_len))
        indices = np.clip(indices, 0, max(0, frame_count - 1)).astype(np.int64)

    # sequential read up to max index, then pick
    max_idx = int(indices.max())
    all_frames = []
    for _ in range(max_idx + 1):
        ret, frame = cap.read()
        if ret:
            all_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        elif all_frames:
            all_frames.append(all_frames[-1])
        else:
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 224
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 224
            all_frames.append(np.zeros((h, w, 3), dtype=np.uint8))
    cap.release()

    return np.stack([all_frames[i] for i in indices])


def clip_transform(buffer, resolution=224):
    """(T, H, W, 3) uint8 → (3, T, H, W) normalized float."""
    x = torch.from_numpy(buffer).permute(0, 3, 1, 2).float() / 255.0
    x = F.interpolate(x, size=(resolution, resolution),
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
                 resolution=224, max_len=32):
        super().__init__()
        self.frames_per_clip = frames_per_clip
        self.frame_step = frame_step
        self.resolution = resolution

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

        #self.video_paths = video_paths
        #self.line_texts = line_texts
        self.video_paths = np.array(video_paths, dtype=object)
        self.line_texts = np.array(line_texts, dtype=object)
        
        self.weights = np.array(scores, dtype=np.float64)
        self.weights /= self.weights.sum()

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

        n_vids = len(set(video_paths))
        print(f'PairDataset: {len(self.video_paths):,} pairs, '
              f'{len(unique_lines):,} unique lines, '
              f'{n_vids:,} videos, '
              f'{len(study_lines):,} studies', flush=True)

    def __len__(self):
        return len(self.video_paths)

    def __getitem__(self, idx):
        for _ in range(10):
            try:
                buffer = load_clip_cv2(
                    self.video_paths[idx],
                    self.frames_per_clip, self.frame_step)
                clip = clip_transform(buffer, self.resolution)

                ids, mask = self.token_cache[self.line_texts[idx]]
                input_ids = torch.from_numpy(ids)
                attn_mask = torch.from_numpy(mask)

                decoder_input = input_ids[:-1]
                labels = input_ids[1:].clone()
                labels[attn_mask[1:] == 0] = -100

                return clip, decoder_input, labels
            except Exception:
                idx = np.random.randint(len(self.video_paths))
                continue

        # fallback: zero sample, ignored by loss
        T = list(self.token_cache.values())[0][0].shape[0] - 1
        return (torch.zeros(3, self.frames_per_clip, self.resolution,
                            self.resolution),
                torch.zeros(T, dtype=torch.long),
                torch.full((T,), -100, dtype=torch.long))
