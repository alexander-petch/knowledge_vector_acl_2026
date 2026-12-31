#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=82G
#SBATCH --time=01:30:00
#SBATCH --output=slurm_outputs/abd/%x-%j.out

set -eo pipefail

model="${1:-}"
case "$model" in
  llama|gemma) ;;
  *) echo "Usage: sbatch slurm/abductive_test.sbatch <llama|gemma>"; exit 1 ;;
esac

module purge
module load Python/3.11.3-GCCcore-12.3.0
source /mnt/parscratch/users/$USER/kv_env_zen3/bin/activate

cd ~/projects/kv_fork
export HF_HOME=/mnt/parscratch/users/$USER/hf_cache
export PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD/src"
export PYTHONUNBUFFERED=1

TEST_DATA=~/projects/art_splits/test_1000.jsonl
VEC="outputs/${model}_abductive_vector.pt"

if [ "$model" = "llama" ]; then
  FIXED_COEFF="0.05"
  DIM_M=123
  DIM_COEFF="0.20"
else
  FIXED_COEFF="5.0"
  DIM_M=65
  DIM_COEFF="40.0"
fi

echo "MODEL=$model TASK=abductive SCHEDULE=unsteered COEFF=0.0 SPLIT=art-test-1000"
python scripts/run_steering.py \
  --config "configs/${model}.yaml" \
  --task abductive \
  --data-path "$TEST_DATA" \
  --vector "$VEC" \
  --coeff 0.0 \
  --schedule fixed

echo "MODEL=$model TASK=abductive SCHEDULE=fixed COEFF=$FIXED_COEFF SPLIT=art-test-1000"
python scripts/run_steering.py \
  --config "configs/${model}.yaml" \
  --task abductive \
  --data-path "$TEST_DATA" \
  --vector "$VEC" \
  --coeff "$FIXED_COEFF" \
  --schedule fixed

echo "MODEL=$model TASK=abductive SCHEDULE=diminishing M=$DIM_M COEFF=$DIM_COEFF SPLIT=art-test-1000"
python scripts/run_steering.py \
  --config "configs/${model}.yaml" \
  --task abductive \
  --data-path "$TEST_DATA" \
  --vector "$VEC" \
  --coeff "$DIM_COEFF" \
  --schedule diminishing \
  --decay-steps "$DIM_M"
