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

from kv_reasoning.data import build_examples, load_records
from kv_reasoning.models import load_causal_lm
from kv_reasoning.steering import decoder_layers, _hidden_from_output
from kv_reasoning.utils import load_config, set_seed

cfg = load_config("configs/gptoss.yaml")
set_seed(cfg["training"].get("seed", 42))
assert torch.cuda.is_available(), "GPU unavailable"

generation = cfg["generation"]
limit = generation["max_new_tokens"]
records = load_records(os.path.expanduser("~/projects/JustLogic/train_dataset.csv"))
records = records[:generation["batch_size"]]
model, tokenizer = load_causal_lm(**cfg["model"])

print(f"max_new_tokens={limit}")

for variant in ("positive", "negative"):
    examples = build_examples(records, "deductive", variant)
    messages = [[{"role": "user", "content": item["prompt"]}] for item in examples]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True,
        return_dict=True, return_tensors="pt", padding=True, truncation=True,
    ).to(model.device)

    collected = []
    state = {"step": 0}

    def hook(_module, _inputs, output):
        if state["step"] > 0:
            collected.append(_hidden_from_output(output)[:, -1, :].detach().float().cpu())
        state["step"] += 1

    handle = decoder_layers(model)[generation["layer_idx"]].register_forward_hook(hook)
    try:
        with torch.no_grad():
            outputs = model.generate(
                **inputs, max_new_tokens=limit, do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
    finally:
        handle.remove()

    tokens = outputs[:, inputs["input_ids"].shape[1]:].cpu()
    steps = torch.stack(collected) if collected else None

    for index, row in enumerate(tokens):
        eos_positions = (row == tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
        eos_index = int(eos_positions[0]) if len(eos_positions) else None
        length = eos_index + 1 if eos_index is not None else len(row)
        text = tokenizer.decode(row, skip_special_tokens=True)

        print(f"{variant} example={index} tokens={length} "
              f"eos={'yes' if eos_index is not None else 'no'} "
              f"apparent_final={'yes' if 'assistantfinal' in text else 'no'}")

        if steps is not None:
            valid = min(eos_index if eos_index is not None else len(row), len(steps))
            if valid:
                unmasked = steps[:, index].mean(dim=0)
                masked = steps[:valid, index].mean(dim=0)
                relative = (unmasked - masked).norm().item() / max(masked.norm().item(), 1e-12)
                print(f"  collected_steps={len(steps)} valid_steps={valid} "
                      f"relative_mask_difference={relative:.6f}")
            else:
                print("  No generated-token activations available to average.")
PY
