#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=82G
#SBATCH --time=03:00:00
#SBATCH --output=slurm_outputs/ded/%x-%j.out

set -eo pipefail

model="${1:-}"
coeff="${2:-}"
if [ -z "$model" ] || [ -z "$coeff" ]; then
  echo "Usage: $0 <llama|gemma|gptoss> <coeff>"
  exit 1
fi

module purge
module load Python/3.11.3-GCCcore-12.3.0
source /mnt/parscratch/users/$USER/kv_env_zen3/bin/activate

cd ~/projects/kv_fork
export HF_HOME=/mnt/parscratch/users/$USER/hf_cache
export PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD/src"
export PYTHONUNBUFFERED=1
VEC="outputs/${model}_ded_300ep_vector.pt"


python - <<'PY'
import csv, os
def keys(path):
    with open(os.path.expanduser(path), encoding="utf-8", newline="") as f:
        return [(r["paragraph"].strip(), r.get("question", r.get("statement", "")).strip()) for r in csv.DictReader(f)]
train = set(keys("~/projects/justlogic_official/train_dataset.csv"))
test = keys("~/projects/JustLogic/test_dataset.csv")
print(f"Exact prompt overlaps with official train set: {sum(k in train for k in test)}/{len(test)}")
PY

for c in 0 0.5; do
  echo "MODEL=$model COEFF=$c SPLIT=generated-test-masked "
  python scripts/run_steering.py \
    --config "configs/${model}.yaml" \
    --task deductive \
    --data-path ~/projects/JustLogic/test_dataset.csv \
    --vector "$VEC" \
    --coeff "$c" \
    --max-new-tokens 1024
done

echo "MODEL=$model COEFF=0.75 SPLIT=generated-test-masked diminishing"
python scripts/run_steering.py \
  --config "configs/${model}.yaml" \
  --task deductive \
  --data-path ~/projects/JustLogic/test_dataset.csv \
  --vector "$VEC" \
  --coeff 0.75 \
  --max-new-tokens 1024 \
  --schedule diminishing \
  --decay-steps "105"



