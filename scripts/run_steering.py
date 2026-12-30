from __future__ import annotations

import argparse

import numpy as np
import torch
from tqdm.auto import tqdm

from kv_reasoning.data import build_examples, load_records
from kv_reasoning.eval import classification_accuracy, inductive_meteor
from kv_reasoning.models import load_causal_lm
from kv_reasoning.steering import generate_batch
from kv_reasoning.utils import load_config, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run steering evaluation.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--task", choices=["deductive", "inductive", "abductive"], required=True)
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--vector", required=True)
    parser.add_argument("--coeff", type=float, required=True)
    parser.add_argument("--steering-mode", choices=["prompt", "generate", "all"], default=None)
    parser.add_argument("--schedule", choices=["fixed", "diminishing"], default="fixed")
    parser.add_argument(
        "--decay-steps",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="Override for max_new_tokens from config, as token count can be affected depending on steering",
    )
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def load_vector(path: str) -> torch.Tensor:
    payload = torch.load(path, map_location="cpu")
    return payload["vector"] if isinstance(payload, dict) and "vector" in payload else payload


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["training"].get("seed", 42))

    records = load_records(args.data_path, dataset_name=args.dataset_name, split=args.split)
    if args.limit:
        records = records[: args.limit]
    examples = build_examples(records, args.task, "negative")

    model, tokenizer = load_causal_lm(**cfg["model"])
    vector = load_vector(args.vector)
    gen_cfg = cfg["generation"]
    batch_size = gen_cfg["batch_size"]
    steering_mode = args.steering_mode or gen_cfg["steering_mode"]
    max_new_tokens = args.max_new_tokens or gen_cfg["max_new_tokens"]

    predictions = []
    labels = []
    all_token_counts = []
    for start in tqdm(range(0, len(examples), batch_size), desc="Generating"):
        batch = examples[start : start + batch_size]
        outputs, token_counts = generate_batch(
            model,
            tokenizer,
            [item["prompt"] for item in batch],
            max_new_tokens=max_new_tokens,
            steering_vector=vector,
            layer_idx=gen_cfg["layer_idx"],
            coeff=args.coeff,
            steering_mode=steering_mode,
            schedule=args.schedule,
            decay_steps=args.decay_steps,
            return_token_counts=True,
        )
        predictions.extend(outputs)
        labels.extend(item["label"] for item in batch)
        all_token_counts.extend(token_counts)

    if all_token_counts:
        arr = np.array(all_token_counts, dtype=np.float64)
        hit_limit = int((arr >= max_new_tokens).sum())
        print(
            f"Output tokens: mean={arr.mean():.1f} median={np.median(arr):.1f} "
            f"p75={np.percentile(arr, 75):.1f} p90={np.percentile(arr, 90):.1f} "
            f"min={int(arr.min())} max={int(arr.max())} hit_limit={hit_limit}/{len(arr)}"
        )

    if args.task == "inductive":
        result = inductive_meteor(predictions, labels)
        print(f"METEOR: {result['meteor']:.4f} ({result['total']} examples)")
    else:
        result = classification_accuracy(predictions, labels, args.task)
        print(f"Accuracy: {result['accuracy']:.4f} ({result['correct']}/{result['total']} valid predictions)")


if __name__ == "__main__":
    main()
