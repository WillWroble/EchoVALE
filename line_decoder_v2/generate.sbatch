#!/bin/bash
#SBATCH --job-name=gen_eval
#SBATCH --output=/lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/line_decoder_v2/logs/gen_%j.out
#SBATCH --error=/lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/line_decoder_v2/logs/gen_%j.err
#SBATCH --gres=gpu:large:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --partition=bch-gpu
#SBATCH --exclude=gpu-b07-0,gpu-b07-1,gpu-b07-2,gpu-b07-3,gpu-b08-0,gpu-b09-0,gpu-b11-0,gpu-b11-1,gpu-b11-2,gpu-b11-3,gpu-22-0,gpu-23-0,gpu-23-1,gpu-23-2,gpu-26-0
source ~/miniconda3/etc/profile.d/conda.sh
conda activate /lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/env
cd /lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/line_decoder_v2
export PYTHONPATH=/lab-share/Cardio-Mayourian-e2/Public/Echo_JEPA:$PYTHONPATH
python -u generate.py \
    --checkpoint results/v8/latest.pt \
    --encoder_checkpoint /lab-share/Cardio-Mayourian-e2/Public/Echo_JEPA/checkpoints/echojepa_vitl_mimic_bch_cooldown/latest.pt \
    --v3_checkpoint /lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/video_pretraining_v3/results/v3/best.pt \
    --clip_line_csv clip_line_table.csv \
    --h5_path /lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/line_tokenizer/data/study_findings.h5 \
    --line_filters /lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/line_tokenizer/ignore_patterns.txt \
    --val_manifest /lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/manifests/platon_val_modern.txt \
    --n_samples 20 \
    --eos_bias 1.2 \
    --repeat_penalty 1.2
