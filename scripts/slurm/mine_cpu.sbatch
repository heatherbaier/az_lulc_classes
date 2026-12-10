#!/bin/bash
# Part B, CPU steps: workset, noun chunks, background noun chunks, phrases, inventory.
#
#   sbatch --export=ALL,CORPUS=v0.5 scripts/slurm/mine_cpu.sbatch
#
# Optional: WORKSET (default = $CORPUS), DATA (default /data/hbaier/azcorpus).
# Partition/QOS names are for ASU Sol; adjust if they differ.
#SBATCH --job-name=azmine-cpu
#SBATCH --partition=general
#SBATCH --qos=public
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=0-08:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
: "${CORPUS:?set CORPUS, e.g. --export=ALL,CORPUS=v0.5}"
WORKSET="${WORKSET:-$CORPUS}"
DATA="${DATA:-/data/hbaier/azcorpus}"

module load mamba/latest
set +u  # conda (de)activation scripts read unset variables
source activate azcorpus-mine
set -u
cd "$SLURM_SUBMIT_DIR"

if [ ! -f "$DATA/mining/$WORKSET/workset.parquet" ]; then
  azcorpus mine workset "$CORPUS" --name "$WORKSET" --data-dir "$DATA"
fi
azcorpus mine nouns "$WORKSET" --data-dir "$DATA"
azcorpus mine background "$WORKSET" --data-dir "$DATA"
azcorpus mine phrases "$WORKSET" --data-dir "$DATA"
azcorpus mine inventory "$WORKSET" --data-dir "$DATA" > "$DATA/mining/$WORKSET/inventory_cpu.txt"
echo "done: $DATA/mining/$WORKSET"
