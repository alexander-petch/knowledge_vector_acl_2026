#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=82G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_outputs/ind/%x-%j.out

set -eo pipefail

model="${1:-}"
case "$model" in
  llama|gemma|gptoss) ;;
  *) echo "Usage: sbatch slurm/inductive_diminishing_val.sbatch <llama|gemma|gptoss>"; exit 1 ;;
esac

module purge
module load Python/3.11.3-GCCcore-12.3.0
source /mnt/parscratch/users/$USER/kv_env_zen3/bin/activate

cd ~/projects/kv_fork
export HF_HOME=/mnt/parscratch/users/$USER/hf_cache
export PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD/src"
export PYTHONUNBUFFERED=1

VAL_DATA=~/projects/deer_splits/val.xlsx
VEC="outputs/${model}_inductive_vector.pt"

if [ "$model" = "llama" ]; then
  M=61
  COEFFS="1.0 1.5 2.0 3.0 4.5"
elif [ "$model" = "gemma" ]; then
  M=24
  COEFFS="5.0 10.0 20.0 40.0 80.0"
else
  M=694
  COEFFS="2.0 4.5 6.0"
fi

for coeff in $COEFFS; do
  echo "MODEL=$model TASK=inductive SCHEDULE=diminishing M=$M COEFF=$coeff SPLIT=deer-val-42"
  python scripts/run_steering.py \
    --config "configs/${model}.yaml" \
    --task inductive \
    --data-path "$VAL_DATA" \
    --vector "$VEC" \
    --coeff "$coeff" \
    --schedule diminishing \
    --decay-steps "$M"
done
