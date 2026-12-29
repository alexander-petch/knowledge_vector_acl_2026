#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=82G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.out

set -eo pipefail

model="${1:-}"
case "$model" in
  llama|gemma|gptoss) ;;
  *) echo "Usage: sbatch slurm/inductive_test.sbatch <llama|gemma|gptoss>"; exit 1 ;;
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
if [ ! -f "$TEST_DATA" ]; then
  python scripts/split_deer.py
fi

if [ "$model" = "llama" ]; then
  COEFFS="0.0 1.0"
elif [ "$model" = "gemma" ]; then
  COEFFS="0.0 40.0"
else
  COEFFS="0.0 4.5"
fi

for coeff in $COEFFS; do
  echo "MODEL=$model TASK=inductive COEFF=$coeff SPLIT=deer-test-85"
  python scripts/run_steering.py \
    --config "configs/${model}.yaml" \
    --task inductive \
    --data-path "$TEST_DATA" \
    --vector "outputs/${model}_inductive_vector.pt" \
    --coeff "$coeff"
done