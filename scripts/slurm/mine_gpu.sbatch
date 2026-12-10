#!/bin/bash
# Part B, GPU steps: embeddings, keyphrases, GLiNER, then the merged inventory.
# Run after mine_cpu.sbatch (keyphrases needs its noun chunks):
#
#   sbatch --export=ALL,WORKSET=v0.5 --dependency=afterok:<cpu job id> scripts/slurm/mine_gpu.sbatch
#
# Optional: DATA (default /data/hbaier/azcorpus), STEPS (default "embed keyphrases gliner").
# Partition/QOS/GPU names are for ASU Sol; adjust if they differ.
#SBATCH --job-name=azmine-gpu
#SBATCH --partition=general
#SBATCH --qos=public
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=0-12:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
: "${WORKSET:?set WORKSET, e.g. --export=ALL,WORKSET=v0.5}"
DATA="${DATA:-/data/hbaier/azcorpus}"
STEPS="${STEPS:-embed keyphrases gliner}"

module load mamba/latest
set +u  # conda (de)activation scripts read unset variables
source activate azcorpus-mine
set -u
cd "$SLURM_SUBMIT_DIR"
export HF_HOME="${HF_HOME:-$DATA/cache/huggingface}"
nvidia-smi --query-gpu=name,memory.total --format=csv

for step in $STEPS; do
  azcorpus mine "$step" "$WORKSET" --data-dir "$DATA"
done
azcorpus mine inventory "$WORKSET" --data-dir "$DATA" > "$DATA/mining/$WORKSET/inventory.txt"
echo "done: $DATA/mining/$WORKSET/inventory.txt"
