from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from datasets import load_dataset


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _key(rec: dict) -> tuple[str, str]:
    return (str(rec["observation_1"]).strip(), str(rec["observation_2"]).strip())


def main() -> None:
    parser = argparse.ArgumentParser(description="Create clean, disjoint ART (allenai/art) JSONL splits.")
    parser.add_argument("--output-dir", default="~/projects/art_splits")
    parser.add_argument("--train-size", type=int, default=4000)
    parser.add_argument("--val-size", type=int, default=532)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    out_dir = Path(args.output_dir).expanduser()
    ds = load_dataset("allenai/art")

    eval_rows = [dict(r) for r in ds["validation"]]
    eval_keys = {_key(r) for r in eval_rows}

    rng = random.Random(args.seed)

    # Sample 4,000 training rows with zero (obs1, obs2) overlap with the 1,532 eval split
    train_pool = [dict(r) for r in ds["train"] if _key(r) not in eval_keys]
    rng.shuffle(train_pool)
    train_rows = train_pool[: args.train_size]

    # Split 1,532 eval rows into disjoint val (532) and held-out test (1,000)
    eval_indices = list(range(len(eval_rows)))
    rng.shuffle(eval_indices)
    val_rows = [eval_rows[i] for i in sorted(eval_indices[: args.val_size])]
    test_rows = [eval_rows[i] for i in sorted(eval_indices[args.val_size :])]

    _write_jsonl(out_dir / f"train_{len(train_rows)}.jsonl", train_rows)
    _write_jsonl(out_dir / f"val_{len(val_rows)}.jsonl", val_rows)
    _write_jsonl(out_dir / f"test_{len(test_rows)}.jsonl", test_rows)
    _write_jsonl(out_dir / f"full_{len(eval_rows)}.jsonl", eval_rows)

    vt_overlap = {_key(r) for r in val_rows} & {_key(r) for r in test_rows}
    tr_overlap = {_key(r) for r in train_rows} & eval_keys
    print(
        f"Wrote ART splits to {out_dir}: "
        f"train={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)}, full={len(eval_rows)} | "
        f"train/eval overlaps={len(tr_overlap)}, val/test overlaps={len(vt_overlap)}"
    )


if __name__ == "__main__":
    main()
