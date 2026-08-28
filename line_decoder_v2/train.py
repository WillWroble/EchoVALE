"""Train clip-level captioning decoder on frozen v3 visual tokens.

Frozen ViT-L + v3 pooler SA blocks → 1568 × 1024 visual tokens.
Trainable CausalDecoder cross-attends and generates clinical lines.

Launch:
    torchrun --standalone --nproc_per_node=4 train.py [args]
"""

import argparse
import json
import math
import os
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import AutoTokenizer

from src.models.vision_transformer import vit_large
from src.models.attentive_pooler import AttentivePooler
from src.hub.backbones import _clean_backbone_key

from model import CausalDecoder
from dataset import PairDataset


# --------------------------------------------------------------------------
# Setup
# --------------------------------------------------------------------------
def warmstart_from_bert(decoder, bert_name='michiyasunaga/BioLinkBERT-large'):
    """Copy token/pos embeddings + SA weights from first 6 BERT layers.
    CA layers stay random init."""
    from transformers import AutoModel
    bert = AutoModel.from_pretrained(bert_name)

    # Embeddings
    decoder.token_emb.weight.data.copy_(
        bert.embeddings.word_embeddings.weight.data)
    max_len = decoder.pos_emb.weight.shape[0]
    decoder.pos_emb.weight.data.copy_(
        bert.embeddings.position_embeddings.weight.data[:max_len])

    # SA layers from BERT layers 0..5
    for i, layer in enumerate(decoder.layers):
        bl = bert.encoder.layer[i]

        # Q/K/V → MHA in_proj
        layer.self_attn.in_proj_weight.data.copy_(torch.cat([
            bl.attention.self.query.weight.data,
            bl.attention.self.key.weight.data,
            bl.attention.self.value.weight.data], dim=0))
        layer.self_attn.in_proj_bias.data.copy_(torch.cat([
            bl.attention.self.query.bias.data,
            bl.attention.self.key.bias.data,
            bl.attention.self.value.bias.data], dim=0))

        # Output projection
        layer.self_attn.out_proj.weight.data.copy_(
            bl.attention.output.dense.weight.data)
        layer.self_attn.out_proj.bias.data.copy_(
            bl.attention.output.dense.bias.data)

        # SA LayerNorm (post-norm in BERT, pre-norm in ours — still better than random)
        layer.sa_norm.weight.data.copy_(
            bl.attention.output.LayerNorm.weight.data)
        layer.sa_norm.bias.data.copy_(
            bl.attention.output.LayerNorm.bias.data)

        # FFN
        layer.ffn[0].weight.data.copy_(bl.intermediate.dense.weight.data)
        layer.ffn[0].bias.data.copy_(bl.intermediate.dense.bias.data)
        layer.ffn[2].weight.data.copy_(bl.output.dense.weight.data)
        layer.ffn[2].bias.data.copy_(bl.output.dense.bias.data)

        # FFN LayerNorm
        layer.ff_norm.weight.data.copy_(bl.output.LayerNorm.weight.data)
        layer.ff_norm.bias.data.copy_(bl.output.LayerNorm.bias.data)

    del bert
    print('Warm-started SA + embeddings from BioLinkBERT-large', flush=True)

def setup_ddp():
    dist.init_process_group(backend='nccl', timeout=timedelta(minutes=60))
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    return rank, world, local_rank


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


def get_cosine_schedule(optimizer, warmup_steps, total_steps):
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def get_visual_tokens(encoder, pooler, clips):
    """Frozen ViT-L → pooler SA blocks → (B, 1568, 1024)."""
    with torch.autocast('cuda', dtype=torch.bfloat16):
        patches = encoder(clips)
        for blk in pooler.blocks:
            patches = blk(patches)
    return patches


def worker_init_fn(worker_id):
    np.random.seed(torch.initial_seed() % 2**32 + worker_id)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--encoder_checkpoint', required=True)
    p.add_argument('--v3_checkpoint', required=True)
    p.add_argument('--clip_line_csv', required=True)
    p.add_argument('--h5_path', required=True)
    p.add_argument('--line_filters', default=None)
    p.add_argument('--train_manifest', required=True)
    p.add_argument('--val_manifest', required=True)
    p.add_argument('--output_dir', default='results/v1')
    p.add_argument('--min_score', type=float, default=0.30)
    p.add_argument('--val_min_score', type=float, default=0.30)
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--weight_decay', type=float, default=0.01)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--steps_per_epoch', type=int, default=8000)
    p.add_argument('--val_steps', type=int, default=500)
    p.add_argument('--warmup_steps', type=int, default=500)
    p.add_argument('--dim', type=int, default=1024)
    p.add_argument('--n_heads', type=int, default=16)
    p.add_argument('--n_layers', type=int, default=6)
    p.add_argument('--max_len', type=int, default=32)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--log_every', type=int, default=50)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--sep_weight', type=float, default=1)
    p.add_argument('--resume', default=None)
    p.add_argument('--warmstart_bert', action='store_true')
    args = p.parse_args()

    rank, world, local_rank = setup_ddp()
    device = torch.device('cuda', local_rank)
    is_main = rank == 0

    out = Path(args.output_dir)
    if is_main:
        out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    # ---- Models ----------------------------------------------------------
    if is_main:
        print('Loading frozen encoder...', flush=True)
    encoder = load_frozen_encoder(args.encoder_checkpoint, device)

    if is_main:
        print('Loading frozen pooler...', flush=True)
    pooler = load_frozen_pooler(args.v3_checkpoint, device)

    tokenizer = AutoTokenizer.from_pretrained('michiyasunaga/BioLinkBERT-large')
    # after tokenizer init
    sep_weight = torch.ones(tokenizer.vocab_size, device=device)
    sep_weight[tokenizer.sep_token_id] = args.sep_weight

    decoder = CausalDecoder(
        vocab_size=tokenizer.vocab_size,
        dim=args.dim, visual_dim=1024, n_heads=args.n_heads,
        n_layers=args.n_layers, max_len=args.max_len, dropout=args.dropout,
    ).to(device)

    if args.warmstart_bert:
        warmstart_from_bert(decoder)
    decoder = DDP(decoder, device_ids=[local_rank])

    n_params = sum(p.numel() for p in decoder.parameters() if p.requires_grad)
    if is_main:
        print(f'Decoder: {n_params / 1e6:.1f}M trainable params', flush=True)

    # ---- Data ------------------------------------------------------------
    if is_main:
        print('Loading training pairs...', flush=True)
    train_ds = PairDataset(
        args.clip_line_csv, args.h5_path, args.line_filters, args.min_score,
        manifest=args.train_manifest, max_len=args.max_len,
    )
    if is_main:
        print('Loading validation pairs...', flush=True)
    val_ds = PairDataset(
        args.clip_line_csv, args.h5_path, args.line_filters, args.val_min_score,
        manifest=args.val_manifest, max_len=args.max_len,
    )

    train_sampler = WeightedRandomSampler(
        train_ds.weights,
        num_samples=args.steps_per_epoch * args.batch_size,
        replacement=True,
    )
    val_sampler = WeightedRandomSampler(
        val_ds.weights,
        num_samples=args.val_steps * args.batch_size,
        replacement=True,
    )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, sampler=train_sampler,
        num_workers=args.num_workers, pin_memory=True,
        drop_last=True, worker_init_fn=worker_init_fn,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, sampler=val_sampler,
        num_workers=args.num_workers, pin_memory=True,
        drop_last=True, worker_init_fn=worker_init_fn,
    )

    # ---- Optimizer -------------------------------------------------------
    optimizer = torch.optim.AdamW(
        decoder.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.steps_per_epoch * args.epochs
    scheduler = get_cosine_schedule(optimizer, args.warmup_steps, total_steps)

    start_epoch = 0
    global_step = 0
    best_val = float('inf')

    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location='cpu', weights_only=False)
        decoder.module.load_state_dict(ckpt['decoder'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        start_epoch = ckpt['epoch'] + 1
        global_step = ckpt['global_step']
        best_val = ckpt['best_val']
        if is_main:
            print(f'Resumed from epoch {start_epoch}, step {global_step}',
                  flush=True)

    # ---- Training --------------------------------------------------------
    log_path = out / 'log.jsonl'

    for epoch in range(start_epoch, args.epochs):
        decoder.train()
        t0 = time.time()
        running_loss = 0.0

        for step, (clips, dec_input, labels) in enumerate(train_loader):
            clips = clips.to(device, non_blocking=True)
            dec_input = dec_input.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            visual = get_visual_tokens(encoder, pooler, clips)

            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = decoder(dec_input, visual)
                loss = F.cross_entropy(
                    logits.float().view(-1, logits.size(-1)),
                    labels.view(-1), ignore_index=-100,
                    weight=sep_weight)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1

            running_loss += loss.item()

            if is_main and (step + 1) % args.log_every == 0:
                avg = running_loss / args.log_every
                lr = scheduler.get_last_lr()[0]
                elapsed = time.time() - t0
                print(f'  ep{epoch} step {step+1}/{args.steps_per_epoch}  '
                      f'loss={avg:.4f}  lr={lr:.2e}  '
                      f'{elapsed:.0f}s', flush=True)
                with open(log_path, 'a') as f:
                    f.write(json.dumps({
                        'epoch': epoch, 'step': global_step,
                        'train_loss': round(avg, 5), 'lr': lr,
                    }) + '\n')
                running_loss = 0.0

        # ---- Validation --------------------------------------------------
        decoder.eval()
        val_loss_sum = 0.0
        val_steps = 0

        with torch.no_grad():
            for clips, dec_input, labels in val_loader:
                clips = clips.to(device, non_blocking=True)
                dec_input = dec_input.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                visual = get_visual_tokens(encoder, pooler, clips)

                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits = decoder(dec_input, visual)
                    loss = F.cross_entropy(
                        logits.float().view(-1, logits.size(-1)),
                        labels.view(-1), ignore_index=-100,
                        weight=sep_weight)

                val_loss_sum += loss.item()
                val_steps += 1

        val_loss = val_loss_sum / max(val_steps, 1)

        # gather across ranks
        val_tensor = torch.tensor(val_loss, device=device)
        dist.all_reduce(val_tensor)
        val_loss = val_tensor.item() / world

        if is_main:
            print(f'  ep{epoch} val_loss={val_loss:.4f}', flush=True)
            with open(log_path, 'a') as f:
                f.write(json.dumps({
                    'epoch': epoch, 'step': global_step,
                    'val_loss': round(val_loss, 5),
                }) + '\n')

        # ---- Generate samples --------------------------------------------
        if is_main:
            decoder.eval()
            with torch.no_grad():
                n_gen = 10
                indices = np.random.choice(len(val_ds), n_gen, replace=False, p=val_ds.weights)
                gen_clips = []
                gen_dec = []
                gen_paths = []
                for i in indices:
                    clip, di, _ = val_ds[i]
                    gen_clips.append(clip)
                    gen_dec.append(di)
                    gen_paths.append(val_ds.video_paths[i])

                clips_t = torch.stack(gen_clips).to(device)
                dec_t = torch.stack(gen_dec).to(device)

                visual = get_visual_tokens(encoder, pooler, clips_t)
                gen_ids = decoder.module.generate(
                    visual, bos_id=tokenizer.cls_token_id,
                    eos_id=tokenizer.sep_token_id)

                gen_texts = tokenizer.batch_decode(
                    gen_ids, skip_special_tokens=True)
                tgt_texts = tokenizer.batch_decode(
                    dec_t, skip_special_tokens=True)

                print('  --- samples ---', flush=True)
                for path, t, g in zip(gen_paths, tgt_texts, gen_texts):
                    print(f'    clip:      {path}')
                    print(f'    target:    {t}')
                    print(f'    generated: {g}')
                    print()
        # ---- Checkpoint --------------------------------------------------
        if is_main:
            ckpt_data = {
                'decoder': decoder.module.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'epoch': epoch,
                'global_step': global_step,
                'best_val': best_val,
                'args': vars(args),
            }
            torch.save(ckpt_data, out / 'latest.pt')
            torch.save(ckpt_data, out / f'epoch{epoch}.pt')
            if val_loss < best_val:
                best_val = val_loss
                torch.save(ckpt_data, out / 'best.pt')
                print(f'  new best val_loss={val_loss:.4f}', flush=True)

        dist.barrier()

    if is_main:
        print('Done.', flush=True)


if __name__ == '__main__':
    main()
