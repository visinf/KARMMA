#!/bin/bash
cd ../..

if [[ $# -lt 1 ]]; then
  echo "Error: GPU ID not specified" 
  echo "Usage: $0 <GPU ID>"            
  echo "Example: $0 2"            
  exit 1
fi

MODALITIES=(
    "video,flow,object-detection"
    "video,flow"
    "video,object-detection"
    "flow,object-detection"
    "video"
    "flow"
    "object-detection"
)

NAMES=(
    "vfo"
    "vf"
    "vo"
    "fo"
    "v"
    "f"
    "o"
)

echo "Running all evaluations of KARMMA_S on SSv2..."
for i in "${!MODALITIES[@]}"; do
    mod="${MODALITIES[$i]}"
    name="${NAMES[$i]}"

    echo "Evaluating modalities: ${mod}"

    python karmma_s.py \
        --experiment_path experiments/ssv2/karmma_s \
        --devices "$1" \
        --eval \
        --eval_mod_drop_rate 0.0 \
        --eval_modalities "${mod}" \
        --results_path results \
        --results_file "ssv2-karmma_s-${name}"
done

for i in {1..9}; do
    mod_drop="0.${i}"

    echo "Evaluating modality drop rate: ${mod_drop}"

    python karmma_s.py \
        --experiment_path experiments/ssv2/karmma_s \
        --devices "$1" \
        --eval \
        --eval_mod_drop_rate "${mod_drop}" \
        --eval_modalities "video,flow,object-detection" \
        --results_path results \
        --results_file "ssv2-karmma_s-${i}0"
done

echo "✅ All experiments finished."
