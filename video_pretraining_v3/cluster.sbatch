#!/bin/bash
#SBATCH --job-name=v3_cluster
#SBATCH --output=/lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/video_pretraining_v3/logs/cluster_%j.out
#SBATCH --error=/lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/video_pretraining_v3/logs/cluster_%j.err
#SBATCH --mem=128G
#SBATCH --cpus-per-task=8
#SBATCH --time=6:00:00
source ~/miniconda3/etc/profile.d/conda.sh
conda activate /lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/env
cd /lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/video_pretraining_v3
mkdir -p logs
python -u /lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/line_tokenizer/cluster.py \
    --npz results/v3/line_embeddings.npz \
    --method kmeans --k 5000 \
    --output_dir results/v3/clusters
