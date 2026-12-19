#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=82G
#SBATCH --time=01:00:00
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

for coeff in 5.0 10.0 20.0 40.0 80.0; do
  echo "MODEL=gemma COEFF=$coeff SPLIT=official-validation-masked"
  python scripts/run_steering.py \
    --config configs/gemma.yaml \
    --task deductive \
    --data-path ~/projects/justlogic_official/validate_dataset.csv \
    --vector outputs/gemma_masked_vector.pt \
    --coeff "$coeff"
done
