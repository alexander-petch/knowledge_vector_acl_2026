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
from kv_reasoning.eval import parse_answer
from kv_reasoning.models import load_causal_lm
from kv_reasoning.utils import load_config, set_seed

cfg = load_config("configs/gptoss.yaml")
set_seed(cfg["training"].get("seed", 42))
assert torch.cuda.is_available(), "GPU unavailable"

records = load_records(os.path.expanduser("~/projects/JustLogic/train_dataset.csv"))
records = records[:cfg["generation"]["batch_size"]]
model, tokenizer = load_causal_lm(**cfg["model"])

for variant in ("positive", "negative"):
    examples = build_examples(records, "deductive", variant)
    prompts = [example["prompt"] for example in examples]
    texts, batch_acts = generate_with_average_activations(
        model, tokenizer, prompts,
        layer_idx=cfg["generation"]["layer_idx"],
        max_new_tokens=cfg["generation"]["max_new_tokens"],
    )

    for index, (text, example) in enumerate(zip(texts, examples)):
        print(f"\n{variant} example={index} label={example['label']}")
        print(f"Parsed: {parse_answer(text, 'deductive')}")
        print(f"Response: {text!r}")

    for index in range(min(2, len(examples))):
        single_text, single_act = generate_with_average_activations(
            model, tokenizer, [prompts[index]],
            layer_idx=cfg["generation"]["layer_idx"],
            max_new_tokens=cfg["generation"]["max_new_tokens"],
        )
        difference = (batch_acts[index] - single_act[0]).norm().item()
        reference = max(single_act[0].norm().item(), 1e-12)
        print(f"\n{variant} example={index}:")
        print(f"Same generated text: {texts[index] == single_text[0]}")
        print(f"Relative activation difference: {difference / reference:.6f}")
PY
