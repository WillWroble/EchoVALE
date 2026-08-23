#!/bin/bash
#SBATCH --job-name=clip_line_table
#SBATCH --output=/lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/line_decoder_v2/logs/build_%j.out
#SBATCH --error=/lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/line_decoder_v2/logs/build_%j.err
#SBATCH --gres=gpu:large:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=512G
#SBATCH --time=1-00:00:00
#SBATCH --exclude=gpu-b11-1
#SBATCH --partition=bch-gpu
source ~/miniconda3/etc/profile.d/conda.sh
conda activate /lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/env
cd /lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/line_decoder_v2
mkdir -p logs
python -u build_clip_line_table.py \
    --npz /lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/video_pretraining_v3/embeddings/clip_encoder_v3_best_4x1024.npz \
    --checkpoint /lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/video_pretraining_v3/results/v3/best.pt \
    --h5_path /lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/line_tokenizer/data/study_findings.h5 \
    --line_filters /lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/line_tokenizer/ignore_patterns.txt \
    --output clip_line_table.csv
