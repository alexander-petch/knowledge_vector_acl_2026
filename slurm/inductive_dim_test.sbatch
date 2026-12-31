#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=82G
#SBATCH --time=03:00:00
#SBATCH --output=slurm_outputs/ind/%x-%j.out

set -eo pipefail

model="${1:-}"
case "$model" in
  llama|gemma|gptoss) ;;
  *) echo "Usage: sbatch slurm/inductive_dim_test.sbatch <llama|gemma|gptoss>"; exit 1 ;;
esac

module purge
module load Python/3.11.3-GCCcore-12.3.0
source /mnt/parscratch/users/$USER/kv_env_zen3/bin/activate

cd ~/projects/kv_fork
export HF_HOME=/mnt/parscratch/users/$USER/hf_cache
export PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD/src"
export PYTHONUNBUFFERED=1

TEST_DATA=~/projects/deer_splits/test.xlsx
VEC="outputs/${model}_inductive_vector.pt"

if [ "$model" = "llama" ]; then
  DIM_M=61
  COEFF=2.0
elif [ "$model" = "gemma" ]; then
  DIM_M=24
  COEFF=5.0
else
  DIM_M=694
  COEFF=6.0
fi

echo "MODEL=$model TASK=inductive SCHEDULE=diminishing M=$DIM_M COEFF=$COEFF SPLIT=deer-test-85"
python scripts/run_steering.py \
  --config "configs/${model}.yaml" \
  --task inductive \
  --data-path "$TEST_DATA" \
  --vector "$VEC" \
  --coeff "$COEFF" \
  --schedule diminishing \
  --decay-steps "$DIM_M"
