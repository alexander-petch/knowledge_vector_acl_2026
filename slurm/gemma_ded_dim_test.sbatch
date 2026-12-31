#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=82G
#SBATCH --time=00:30:00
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

TEST_DATA=~/projects/JustLogic/test_dataset.csv
VEC="outputs/gemma_masked_vector.pt"

echo "MODEL=gemma TASK=deductive SCHEDULE=unsteered COEFF=0.0 SPLIT=generated-test"
python scripts/run_steering.py \
  --config configs/gemma.yaml \
  --task deductive \
  --data-path "$TEST_DATA" \
  --vector "$VEC" \
  --coeff 0.0 \
  --schedule fixed

echo "MODEL=gemma TASK=deductive SCHEDULE=diminishing MODE=all M=7 COEFF=20.0 SPLIT=generated-test"
python scripts/run_steering.py \
  --config configs/gemma.yaml \
  --task deductive \
  --data-path "$TEST_DATA" \
  --vector "$VEC" \
  --coeff 20.0 \
  --steering-mode all \
  --schedule diminishing \
  --decay-steps 7
