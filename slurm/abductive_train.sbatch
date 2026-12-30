#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=82G
#SBATCH --time=06:00:00
#SBATCH --output=slurm_outputs/abd/%x-%j.out

set -eo pipefail

model="${1:-}"
case "$model" in
  llama|gemma|gptoss) ;;
  *) echo "Usage: sbatch slurm/abductive_smoke.sbatch <llama|gemma|gptoss>"; exit 1 ;;
esac

module purge
module load Python/3.11.3-GCCcore-12.3.0
source /mnt/parscratch/users/$USER/kv_env_zen3/bin/activate

cd ~/projects/kv_fork
export HF_HOME=/mnt/parscratch/users/$USER/hf_cache
export PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD/src"
export PYTHONUNBUFFERED=1

mkdir -p outputs

SPLIT_DIR=~/projects/art_splits
if [ ! -f "$SPLIT_DIR/train_4000.jsonl" ]; then
  python scripts/split_art.py --output-dir "$SPLIT_DIR"
fi

echo "MODEL=$model TASK=abductive SPLIT=train_4000"
python scripts/extract_activations.py \
  --config "configs/${model}.yaml" \
  --task abductive \
  --data-path "$SPLIT_DIR/train_4000.jsonl" \
  --output "outputs/${model}_abductive_activations.pt"

echo "MODEL=$model TASK=abductive SPLIT=train_4000 VECTOR=abductive"
python scripts/train_naive_vectors.py \
  --config "configs/${model}.yaml" \
  --activation-file "outputs/${model}_abductive_activations.pt" \
  --output "outputs/${model}_abductive_vector.pt"
