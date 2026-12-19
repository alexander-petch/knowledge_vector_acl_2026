#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=82G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%j.out

set -eo pipefail

model="${1:-}"
case "$model" in
  gptoss) coeffs="0.0 0.5" ;;
  deepseek) coeffs="0.0 2.0" ;;
  *) echo "Use gptoss or deepseek"; exit 1 ;;
esac

module purge
module load Python/3.11.3-GCCcore-12.3.0
source /mnt/parscratch/users/$USER/kv_env_zen3/bin/activate

cd ~/projects/knowledge_vector_acl_2026
export HF_HOME=/mnt/parscratch/users/$USER/hf_cache
export PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD/src"
export PYTHONUNBUFFERED=1

for coeff in $coeffs; do
  echo "MODEL=$model COEFF=$coeff SPLIT=test"
  python scripts/run_steering.py \
    --config "configs/${model}.yaml" \
    --task deductive \
    --data-path ../JustLogic/test_dataset.csv \
    --vector "outputs/${model}_full_vector.pt" \
    --coeff "$coeff"
done
