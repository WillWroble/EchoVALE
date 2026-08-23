#!/bin/bash
#SBATCH --job-name=eval_ext_chd
#SBATCH --output=/lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/echofocus_mini/logs/eval_ext_chd_%j.out
#SBATCH --error=/lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/echofocus_mini/logs/eval_ext_chd_%j.err
#SBATCH --mem=256G
#SBATCH --gres=gpu:1
#SBATCH --time=1:00:00
#SBATCH --partition=bch-gpu-pe
set -e
source ~/miniconda3/etc/profile.d/conda.sh
conda activate /lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/env
cd /lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/echofocus_mini

python -u eval_external_chd.py \
    --checkpoint results/fl_jepa_baseline_v2/best.pt \
    --embeddings ../video_pretraining_v2/embeddings/fl_echojepa_baseline_v2_4x1024_outside.npz \
    --train_manifest ../manifests/platon_train.txt \
    --output_dir results/fl_jepa_baseline_v2/external
