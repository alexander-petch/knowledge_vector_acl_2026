#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=82G
#SBATCH --time=2-00:00:00
#SBATCH --output=slurm-%x-%j.out

set -eo pipefail

module purge
module load Python/3.11.3-GCCcore-12.3.0
source /mnt/parscratch/users/$USER/kv_env_zen3/bin/activate

cd ~/projects/kv_paper_replication
export HF_HOME=/mnt/parscratch/users/$USER/hf_cache
export PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD/src"
export PYTHONUNBUFFERED=1

mkdir -p outputs

python scripts/extract_activations.py \
  --config configs/gptoss.yaml \
  --task deductive \
  --data-path ~/projects/justlogic_official/train_dataset.csv \
  --output outputs/gptoss_masked_activations.pt

python scripts/train_naive_vectors.py \
  --config configs/gptoss.yaml \
  --activation-file outputs/gptoss_masked_activations.pt \
  --output outputs/gptoss_masked_vector.pt
