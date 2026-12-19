#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=82G
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%x-%j.out

set -eo pipefail

module purge
module load Python/3.11.3-GCCcore-12.3.0
source /mnt/parscratch/users/$USER/kv_env_zen3/bin/activate

cd ~/projects/kv_paper_replication
export HF_HOME=/mnt/parscratch/users/$USER/hf_cache
export PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD/src"
export PYTHONUNBUFFERED=1

python - <<'PY'
import os, torch
from kv_reasoning.data import build_examples, load_records
from kv_reasoning.models import load_causal_lm
from kv_reasoning.steering import decoder_layers, _hidden_from_output
from kv_reasoning.utils import load_config, set_seed

records = load_records(os.path.expanduser("~/projects/justlogic_official/train_dataset.csv"))[:16]

for model_name in ("llama", "gemma"):
    cfg = load_config(f"configs/{model_name}.yaml")
    set_seed(cfg["training"].get("seed", 42))
    gen = cfg["generation"]
    model, tokenizer = load_causal_lm(**cfg["model"])
    print(f"\n=== {model_name.upper()} (limit={gen['max_new_tokens']}) ===")

    for variant in ("positive", "negative"):
        examples = build_examples(records, "deductive", variant)
        messages = [[{"role": "user", "content": item["prompt"]}] for item in examples]
        inputs = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt", padding=True, truncation=True,
        ).to(model.device)

        collected, state = [], {"step": 0}
        def hook(_m, _i, out):
            if state["step"] > 0:
                collected.append(_hidden_from_output(out)[:, -1, :].detach().float().cpu())
            state["step"] += 1

        h = decoder_layers(model)[gen["layer_idx"]].register_forward_hook(hook)
        try:
            with torch.no_grad():
                outputs = model.generate(
                    **inputs, max_new_tokens=gen["max_new_tokens"], do_sample=False,
                    pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                )
        finally:
            h.remove()

        tokens = outputs[:, inputs["input_ids"].shape[1]:].cpu()
        steps = torch.stack(collected) if collected else None
        hit_limit, diffs, lens = 0, [], []
        for idx, row in enumerate(tokens):
            eos = (row == tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
            eos_i = int(eos[0]) if len(eos) else None
            length = eos_i + 1 if eos_i is not None else len(row)
            lens.append(length)
            if eos_i is None:
                hit_limit += 1
            if steps is not None:
                valid = min(eos_i if eos_i is not None else len(row), len(steps))
                if valid:
                    unm = steps[:, idx].mean(dim=0)
                    msk = steps[:valid, idx].mean(dim=0)
                    diffs.append((unm - msk).norm().item() / max(msk.norm().item(), 1e-12))
        print(f"  {variant}: min={min(lens)} max={max(lens)} hit_limit={hit_limit}/16 "
              f"mean_mask_diff={sum(diffs)/len(diffs):.4f} max_mask_diff={max(diffs):.4f}")

    del model
    torch.cuda.empty_cache()
PY
