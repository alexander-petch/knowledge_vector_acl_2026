#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=82G
#SBATCH --time=16:00:00
#SBATCH --output=slurm_outputs/ded/%x-%j.out

set -eo pipefail

module purge
module load Python/3.11.3-GCCcore-12.3.0
source /mnt/parscratch/users/$USER/kv_env_zen3/bin/activate

cd ~/projects/kv_fork
export HF_HOME=/mnt/parscratch/users/$USER/hf_cache
export PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD/src"
export PYTHONUNBUFFERED=1

VAL_DATA=~/projects/justlogic_official/validate_dataset.csv
VEC="outputs/gptoss_ded_300ep_vector.pt"

if [ ! -f "$VEC" ]; then
  python scripts/train_naive_vectors.py \
    --config configs/gptoss.yaml \
    --activation-file outputs/gptoss_masked_activations.pt \
    --output "$VEC"
fi

# magnitude of the vector grew with retraining, adjusted coefficients
for coeff in 0.25 0.5 1.0 2.0; do
  echo "MODEL=gptoss TASK=deductive VEC=300ep SCHEDULE=fixed COEFF=$coeff SPLIT=official-val"
  python scripts/run_steering.py \
    --config configs/gptoss.yaml \
    --task deductive \
    --data-path "$VAL_DATA" \
    --vector "$VEC" \
    --coeff "$coeff" \
    --schedule fixed
done
