#!/bin/bash
#SBATCH --job-name=fetal_panecho
#SBATCH --output=/lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/logs/fetal_panecho_%j.out
#SBATCH --error=/lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/logs/fetal_panecho_%j.err
#SBATCH --partition=bch-compute
#SBATCH --mem=4G
#SBATCH --time=1:00:00

cd /lab-share/Cardio-Mayourian-e2/Public/Fetal_Echo_Embeddings

n_int=0; n_ext=0; n_miss=0

tail -n +2 fetal_echo_eventid.csv | tr -d '\r' | while read sid; do
  src_int="../Echo_Embeddings/Internal/${sid}_trim_embed.hdf5"
  src_ext="../Echo_Embeddings/Outside/${sid}_trim_embed.hdf5"
  if [ -f "$src_int" ]; then
    cp "$src_int" PanEcho/internal/
  elif [ -f "$src_ext" ]; then
    cp "$src_ext" PanEcho/external/
  else
    echo "MISSING: $sid"
  fi
done

echo "Done: $(ls PanEcho/internal | wc -l) internal, $(ls PanEcho/external | wc -l) external"
