#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=82G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out

set -eo pipefail

model="${1:-}"
case "$model" in
  llama|gemma|gptoss) ;;
  *) echo "Usage: sbatch slurm/inductive_smoke.sbatch <llama|gemma|gptoss>"; exit 1 ;;
esac

module purge
module load Python/3.11.3-GCCcore-12.3.0
source /mnt/parscratch/users/$USER/kv_env_zen3/bin/activate

cd ~/projects/kv_fork
export HF_HOME=/mnt/parscratch/users/$USER/hf_cache
export PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD/src"
export PYTHONUNBUFFERED=1

mkdir -p outputs

TRAIN_DATA=~/projects/DEER/Data/DEER/Hypothetical_Induction_train.xlsx
TEST_DATA=~/projects/DEER/Data/DEER/Hypothetical_Induction_test.xlsx

echo "=== Sanity check: DEER prompt formatting & offline METEOR ==="
python - <<PY
from kv_reasoning.data import load_records, build_examples
from kv_reasoning.eval import inductive_meteor

rows = load_records("$TRAIN_DATA")
print(f"Loaded {len(rows)} DEER train rows")
pos = build_examples(rows[:1], "inductive", "positive")[0]
neg = build_examples(rows[:1], "inductive", "negative")[0]
assert "nan" not in pos["prompt"].lower().splitlines(), "Found literal 'nan' line in prompt!"
print("--- POSITIVE PROMPT (row 0) ---\n" + pos["prompt"])
print("--- NEGATIVE PROMPT (row 0) ---\n" + neg["prompt"])
print("--- LABEL (row 0) ---\n" + pos["label"])
print("Offline METEOR check:", inductive_meteor([pos["label"]], [pos["label"]]))
PY

echo "=== Step 1: Extract inductive contrastive activations ($model) ==="
python scripts/extract_activations.py \
  --config "configs/${model}.yaml" \
  --task inductive \
  --data-path "$TRAIN_DATA" \
  --output "outputs/${model}_inductive_activations.pt"

echo "=== Step 2: Train naive inductive vector ($model) ==="
python scripts/train_naive_vectors.py \
  --config "configs/${model}.yaml" \
  --activation-file "outputs/${model}_inductive_activations.pt" \
  --output "outputs/${model}_inductive_vector.pt"

echo "=== Step 3: End-to-end steering smoke check (16 test rows, coeff 0.0 vs 1.0) ==="
for coeff in 0.0 1.0; do
  echo "MODEL=$model TASK=inductive COEFF=$coeff LIMIT=16"
  python scripts/run_steering.py \
    --config "configs/${model}.yaml" \
    --task inductive \
    --data-path "$TEST_DATA" \
    --vector "outputs/${model}_inductive_vector.pt" \
    --coeff "$coeff" \
    --limit 16
done
