#!/bin/bash
#SBATCH --job-name=fetal_jepa
#SBATCH --output=/lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/logs/fetal_jepa_%j.out
#SBATCH --error=/lab-share/Cardio-Mayourian-e2/Public/Echo_Clip/logs/fetal_jepa_%j.err
#SBATCH --partition=bch-compute
#SBATCH --mem=4G
#SBATCH --time=1:00:00

cd /lab-share/Cardio-Mayourian-e2/Public

tail -n +2 Fetal_Echo_Embeddings/fetal_echo_eventid.csv | tr -d '\r' | while read sid; do
  src_int="Echo_JEPA_Embeddings/MIMIC_1024d/${sid}_trim_embed.hdf5"
  src_ext="Echo_JEPA_Embeddings/MIMIC_1024d_outside/${sid}_trim_embed.hdf5"
  if [ -f "$src_int" ]; then
    cp "$src_int" Fetal_Echo_Embeddings/EchoJEPA/internal/
  elif [ -f "$src_ext" ]; then
    cp "$src_ext" Fetal_Echo_Embeddings/EchoJEPA/external/
  else
    echo "MISSING: $sid"
  fi
done

echo "Done: $(ls Fetal_Echo_Embeddings/EchoJEPA/internal | wc -l) internal, $(ls Fetal_Echo_Embeddings/EchoJEPA/external | wc -l) external"
