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

cd ~/projects/knowledge_vector_acl_2026
export HF_HOME=/mnt/parscratch/users/$USER/hf_cache
export PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD/src"
export PYTHONUNBUFFERED=1

python - <<'PY'
import os
import torch

from kv_reasoning.activations import generate_with_average_activations
from kv_reasoning.data import build_examples, load_records
from kv_reasoning.models import load_causal_lm

assert torch.cuda.is_available(), "GPU unavailable"

data_path = os.path.expanduser("~/projects/justlogic_official/train_dataset.csv")
record = load_records(data_path)[:1]

examples = [
    build_examples(record, "deductive", variant)[0]
    for variant in ("positive", "negative")
]
assert all(example["prompt"].strip() for example in examples), "Empty prompt template"
assert examples[0]["prompt"] != examples[1]["prompt"], "Prompts are identical"

model, tokenizer = load_causal_lm(
    model_id="meta-llama/Llama-3.1-8B-Instruct",
    dtype="bfloat16",
    device_map="auto",
)

for variant, example in zip(("positive", "negative"), examples):
    texts, activations = generate_with_average_activations(
        model, tokenizer, [example["prompt"]], layer_idx=13, max_new_tokens=128
    )
    print(f"\n{variant.upper()} PROMPT:\n{example['prompt']}")
    print(f"LABEL: {example['label']}\nGENERATED: {texts[0]}")
    print(f"Activation shape: {tuple(activations.shape)}")
    print(f"Activation norm: {activations.norm().item():.4f}")

print("\nLlama smoke test completed.")
PY
