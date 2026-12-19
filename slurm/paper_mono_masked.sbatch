#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=82G
#SBATCH --time=1-12:00:00
#SBATCH --output=slurm-%x-%j.out

set -eo pipefail

model="${1:-}"
case "$model" in
  llama|gemma) ;;
  *) echo "Use llama or gemma"; exit 1 ;;
esac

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
  --config "configs/${model}.yaml" \
  --task deductive \
  --data-path ~/projects/justlogic_official/train_dataset.csv \
  --output "outputs/${model}_masked_activations.pt"

python scripts/train_naive_vectors.py \
  --config "configs/${model}.yaml" \
  --activation-file "outputs/${model}_masked_activations.pt" \
  --output "outputs/${model}_masked_vector.pt"

for coeff in 0.0 0.5 1.0 2.0; do
  echo "MODEL=$model COEFF=$coeff SPLIT=official-validation-masked"
  python scripts/run_steering.py \
    --config "configs/${model}.yaml" \
    --task deductive \
    --data-path ~/projects/justlogic_official/validate_dataset.csv \
    --vector "outputs/${model}_masked_vector.pt" \
    --coeff "$coeff"
done
