#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=82G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%j.out

set -eo pipefail

module purge
module load Python/3.11.3-GCCcore-12.3.0
source /mnt/parscratch/users/$USER/kv_env_zen3/bin/activate

cd ~/projects/knowledge_vector_acl_2026
export HF_HOME=/mnt/parscratch/users/$USER/hf_cache
export PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD/src"
export PYTHONUNBUFFERED=1

python - <<'PY'
import csv
import os

def keys(path):
    with open(os.path.expanduser(path), encoding="utf-8", newline="") as file:
        return [
            (row["paragraph"].strip(), row.get("question", row.get("statement", "")).strip())
            for row in csv.DictReader(file)
        ]

train = set(keys("~/projects/JustLogic/train_dataset.csv"))
validation = keys("~/projects/justlogic_official/validate_dataset.csv")
print(f"Exact prompt overlaps with original training set: {sum(item in train for item in validation)}")
PY

for coeff in 0.0 0.5; do
  echo "MODEL=gptoss COEFF=$coeff SPLIT=official-validation"
  python scripts/run_steering.py \
    --config configs/gptoss.yaml \
    --task deductive \
    --data-path ~/projects/justlogic_official/validate_dataset.csv \
    --vector outputs/gptoss_full_vector.pt \
    --coeff "$coeff"
done
