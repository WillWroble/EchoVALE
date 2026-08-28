#!/bin/bash
#SBATCH --job-name=v3_encode
#SBATCH --output=/lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/video_pretraining_v3/logs/encode_%j.out
#SBATCH --error=/lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/video_pretraining_v3/logs/encode_%j.err
#SBATCH --partition=bch-gpu-pe
#SBATCH --gres=gpu:large:1
#SBATCH --mem=128G
#SBATCH --time=8:00:00
source ~/miniconda3/etc/profile.d/conda.sh
conda activate /lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/env
cd /lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/video_pretraining_v3
mkdir -p logs
export PYTHONPATH=/lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/line_tokenizer_v2:$PYTHONPATH
python -u encode.py \
    --checkpoint results/v3/best.pt \
    --h5_path /lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/line_tokenizer/data/study_findings.h5 \
    --line_filters /lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/line_tokenizer/ignore_patterns.txt \
    --manifest /lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/manifests/platon_val_modern.txt \
    --output results/v3/line_embeddings.npz
