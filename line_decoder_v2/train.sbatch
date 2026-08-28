#!/bin/bash
#SBATCH --job-name=line_decoder
#SBATCH --output=/lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/line_decoder_v2/logs/train_%j.out
#SBATCH --error=/lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/line_decoder_v2/logs/train_%j.err
#SBATCH --gres=gpu:large:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=512G
#SBATCH --time=7-00:00:00
#SBATCH --partition=bch-gpu
##SBATCH --exclude=gpu-21-0,gpu-b07-0,gpu-b07-1,gpu-b07-2,gpu-b07-3,gpu-b08-0,gpu-b09-0,gpu-b11-0,gpu-b11-1,gpu-b11-2,gpu-b11-3
#SBATCH --exclude=gpu-b07-0,gpu-b07-1,gpu-b07-2,gpu-b07-3,gpu-b08-0,gpu-b09-0,gpu-b11-0,gpu-b11-1,gpu-b11-2,gpu-b11-3,gpu-22-0,gpu-23-0,gpu-23-1,gpu-23-2,gpu-26-0
source ~/miniconda3/etc/profile.d/conda.sh
conda activate /lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/env
cd /lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/line_decoder_v2
mkdir -p logs results
export PYTHONPATH=/lab-share/Cardio-Mayourian-e2/Public/Echo_JEPA:$PYTHONPATH
torchrun --standalone --nproc_per_node=4 train.py \
    --encoder_checkpoint /lab-share/Cardio-Mayourian-e2/Public/Echo_JEPA/checkpoints/echojepa_vitl_mimic_bch_cooldown/latest.pt \
    --v3_checkpoint /lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/video_pretraining_v3/results/v3/best.pt \
    --clip_line_csv clip_line_table.csv \
    --h5_path /lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/line_tokenizer/data/study_findings.h5 \
    --line_filters /lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/line_tokenizer/ignore_patterns.txt \
    --train_manifest /lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/manifests/platon_train.txt \
    --val_manifest /lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/manifests/platon_val.txt \
    --output_dir results/v8 \
    --min_score 0.30 \
    --val_min_score 0.30 \
    --batch_size 128 \
    --lr 1e-4 \
    --epochs 240 \
    --steps_per_epoch 300 \
    --val_steps 50 \
    --warmup_steps 500 \
    --sep_weight 10.0 \
    --warmstart_bert \
    --resume results/v8/latest.pt
