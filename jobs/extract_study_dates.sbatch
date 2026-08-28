#!/bin/bash
#SBATCH --job-name=fetal_dates
#SBATCH --output=/lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/logs/fetal_dates_%a.out
#SBATCH --error=/lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/logs/fetal_dates_%a.err
#SBATCH --partition=bch-compute
#SBATCH --array=0-42
#SBATCH --mem=4G
#SBATCH --time=1:00:00

source ~/miniconda3/etc/profile.d/conda.sh
conda activate /lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/env
python -u /lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/code/extract_study_dates.py $SLURM_ARRAY_TASK_ID
