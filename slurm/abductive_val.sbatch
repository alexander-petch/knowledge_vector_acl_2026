#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=82G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_outputs/abd/%x-%j.out

set -eo pipefail

model="${1:-}"
case "$model" in
  llama|gemma|gptoss) ;;
  *) echo "Usage: sbatch slurm/abductive_val.sbatch <llama|gemma|gptoss>"; exit 1 ;;
esac

module purge
module load Python/3.11.3-GCCcore-12.3.0
source /mnt/parscratch/users/$USER/kv_env_zen3/bin/activate

cd ~/projects/kv_fork
export HF_HOME=/mnt/parscratch/users/$USER/hf_cache
export PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD/src"
export PYTHONUNBUFFERED=1

VAL_DATA=~/projects/art_splits/val_532.jsonl
VEC="outputs/${model}_abductive_vector.pt"

if [ "$model" = "llama" ]; then
  FIXED_COEFFS="0.0 0.05 0.1 0.2 0.3 0.5"
  DIM_M=123
  DIM_COEFFS="0.2 0.3 0.5 0.75 1.0"
elif [ "$model" = "gemma" ]; then
  FIXED_COEFFS="0.0 1.0 5.0 10.0 20.0 40.0"
  DIM_M=65
  DIM_COEFFS="5.0 10.0 20.0 40.0 80.0"
else
  FIXED_COEFFS="0.0 0.25 0.5 1.0 2.0"
  DIM_M=""
  DIM_COEFFS=""
fi

for coeff in $FIXED_COEFFS; do
  echo "MODEL=$model TASK=abductive SCHEDULE=fixed COEFF=$coeff SPLIT=art-val-532"
  python scripts/run_steering.py \
    --config "configs/${model}.yaml" \
    --task abductive \
    --data-path "$VAL_DATA" \
    --vector "$VEC" \
    --coeff "$coeff" \
    --schedule fixed
done

for coeff in $DIM_COEFFS; do
  echo "MODEL=$model TASK=abductive SCHEDULE=diminishing M=$DIM_M COEFF=$coeff SPLIT=art-val-532"
  python scripts/run_steering.py \
    --config "configs/${model}.yaml" \
    --task abductive \
    --data-path "$VAL_DATA" \
    --vector "$VEC" \
    --coeff "$coeff" \
    --schedule diminishing \
    --decay-steps "$DIM_M"
done
