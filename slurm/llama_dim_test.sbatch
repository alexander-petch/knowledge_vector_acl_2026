#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=82G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out

set -eo pipefail

module purge
module load Python/3.11.3-GCCcore-12.3.0
source /mnt/parscratch/users/$USER/kv_env_zen3/bin/activate

cd ~/projects/kv_fork
export HF_HOME=/mnt/parscratch/users/$USER/hf_cache
export PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD/src"
export PYTHONUNBUFFERED=1

TEST_DATA=~/projects/JustLogic/test_dataset.csv
VEC="outputs/llama_masked_vector.pt"

echo "MODEL=llama SCHEDULE=unsteered MODE=generate M=none COEFF=0.0 SPLIT=generated-test"
python scripts/run_steering.py \
  --config configs/llama.yaml \
  --task deductive \
  --data-path "$TEST_DATA" \
  --vector "$VEC" \
  --coeff 0.0 \
  --schedule fixed

echo "MODEL=llama SCHEDULE=fixed MODE=generate M=none COEFF=1.0 SPLIT=generated-test"
python scripts/run_steering.py \
  --config configs/llama.yaml \
  --task deductive \
  --data-path "$TEST_DATA" \
  --vector "$VEC" \
  --coeff 1.0 \
  --schedule fixed

echo "MODEL=llama SCHEDULE=diminishing MODE=generate M=105 COEFF=3.0 SPLIT=generated-test"
python scripts/run_steering.py \
  --config configs/llama.yaml \
  --task deductive \
  --data-path "$TEST_DATA" \
  --vector "$VEC" \
  --coeff 3.0 \
  --schedule diminishing \
  --decay-steps 105
