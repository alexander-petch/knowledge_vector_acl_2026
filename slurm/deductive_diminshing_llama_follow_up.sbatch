#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=82G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out

set -eo pipefail

model="${1:-llama}"
case "$model" in
  llama) ;;
  *) echo "Usage: sbatch slurm/llama_dim_followup.sbatch llama"; exit 1 ;;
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
VEC="outputs/${model}_masked_vector.pt"

for coeff in 3.5 4.0 5.0; do
  echo "MODEL=llama SCHEDULE=diminishing MODE=generate M=105 COEFF=$coeff SPLIT=official-val"
  python scripts/run_steering.py \
    --config configs/llama.yaml \
    --task deductive \
    --data-path "$VAL_DATA" \
    --vector "$VEC" \
    --coeff "$coeff" \
    --schedule diminishing \
    --decay-steps 105
done

echo "MODEL=llama SCHEDULE=fixed MODE=generate M=none COEFF=1.0 SPLIT=official-val"
python scripts/run_steering.py \
  --config configs/llama.yaml \
  --task deductive \
  --data-path "$VAL_DATA" \
  --vector "$VEC" \
  --coeff 1.0 \
  --schedule fixed