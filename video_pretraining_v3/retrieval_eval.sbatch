#!/bin/bash
#SBATCH --job-name=retrieval
#SBATCH --output=/lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/video_pretraining_v3/logs/retrieval_%j.out
#SBATCH --error=/lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/video_pretraining_v3/logs/retrieval_%j.err
#SBATCH --partition=bch-gpu-pe
#SBATCH --gres=gpu:large:1
#SBATCH --mem=256G
#SBATCH --time=1-00:00:00
source ~/miniconda3/etc/profile.d/conda.sh
conda activate /lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/env
cd /lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/video_pretraining_v3
export PYTHONPATH=/lab-share/Cardio-Mayourian-e2/Public/Echo_JEPA:$PYTHONPATH
mkdir -p logs
python -u retrieval_eval.py \
    --embeddings embeddings/clip_encoder_v3_best_4x1024_outside.npz \
    --v3_checkpoint results/v3/best.pt \
    --val_manifest /lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/manifests/study_outside.txt \
    --h5_dir /lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/line_tokenizer/data \
    --line_filters /lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/line_tokenizer/ignore_patterns.txt \
    --output_dir results/retrieval/v3/best/external \
    --n_clips 10000
