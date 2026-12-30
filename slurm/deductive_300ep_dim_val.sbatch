#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=82G
#SBATCH --time=03:00:00
#SBATCH --output=slurm_outputs/ded/%x-%j.out

set -eo pipefail

model="${1:-}"
case "$model" in
  llama|gptoss) ;;
  *) echo "Usage: sbatch slurm/deductive_300ep_dim_val.sbatch <llama|gptoss>"; exit 1 ;;
esac

module purge
module load Python/3.11.3-GCCcore-12.3.0
source /mnt/parscratch/users/$USER/kv_env_zen3/bin/activate

cd ~/projects/kv_fork
export HF_HOME=/mnt/parscratch/users/$USER/hf_cache
export PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD/src"
export PYTHONUNBUFFERED=1

VAL_DATA=~/projects/justlogic_official/validate_dataset.csv
VEC="outputs/${model}_ded_300ep_vector.pt"

if [ ! -f "$VEC" ]; then
  python scripts/train_naive_vectors.py \
    --config "configs/${model}.yaml" \
    --activation-file "outputs/${model}_masked_activations.pt" \
    --output "$VEC"
fi

if [ "$model" = "llama" ]; then
  M=105
  COEFFS="0.5 0.75 1.0 1.5"
else
  M=765
  COEFFS="0.5 1.0 2.0"
fi

for coeff in $COEFFS; do
  echo "MODEL=$model TASK=deductive VEC=300ep SCHEDULE=diminishing M=$M COEFF=$coeff SPLIT=official-val"
  python scripts/run_steering.py \
    --config "configs/${model}.yaml" \
    --task deductive \
    --data-path "$VAL_DATA" \
    --vector "$VEC" \
    --coeff "$coeff" \
    --schedule diminishing \
    --decay-steps "$M"
done
