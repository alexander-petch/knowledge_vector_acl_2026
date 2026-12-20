from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch


def decoder_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise AttributeError("Could not find decoder layers on this model.")


def _replace_hidden(output, hidden: torch.Tensor):
    if isinstance(output, tuple):
        return (hidden,) + output[1:]
    return hidden


def _hidden_from_output(output) -> torch.Tensor:
    return output[0] if isinstance(output, tuple) else output


def _eos_token_ids(tokenizer) -> set[int]:
    eos = tokenizer.eos_token_id
    if eos is None:
        return set()
    if isinstance(eos, (list, tuple, set)):
        return {int(x) for x in eos}
    return {int(eos)}


@contextmanager
def steering_hook(
    model,
    vector: torch.Tensor,
    layer_idx: int,
    coeff: float,
    mode: str = "generate",
    schedule: str = "fixed",
    decay_steps: int | None = None,
) -> Iterator[None]:
    """Add a steering vector to the last-token residual stream during generation."""

    if mode not in {"prompt", "generate", "all"}:
        raise ValueError("mode must be one of: prompt, generate, all")
    if schedule not in {"fixed", "diminishing"}:
        raise ValueError("schedule must be one of: fixed, diminishing")

    state = {"step": 0, "steered_step": 0}

    def hook(_module, _inputs, output):
        hidden = _hidden_from_output(output)
        should_apply = (
            mode == "all"
            or (mode == "prompt" and state["step"] == 0)
            or (mode == "generate" and state["step"] > 0)
        )
        state["step"] += 1
        if not should_apply:
            return output

        i_minus_1 = state["steered_step"]
        state["steered_step"] += 1

        if schedule == "diminishing":
            if decay_steps is None or decay_steps <= 1:
                scale = 1.0 if i_minus_1 == 0 else 0.0
            else:
                scale = max(0.0, 1.0 - (i_minus_1 / (decay_steps - 1)))
            step_coeff = coeff * scale
        else:
            step_coeff = coeff

        if step_coeff == 0.0:
            return output

        steered = hidden.clone()
        direction = vector.to(device=steered.device, dtype=steered.dtype)
        steered[:, -1, :] = steered[:, -1, :] + step_coeff * direction
        return _replace_hidden(output, steered)

    handle = decoder_layers(model)[layer_idx].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def generate_batch(
    model,
    tokenizer,
    prompts: list[str],
    max_new_tokens: int = 512,
    steering_vector: torch.Tensor | None = None,
    layer_idx: int = 13,
    coeff: float = 1.0,
    steering_mode: str = "generate",
    schedule: str = "fixed",
    decay_steps: int | None = None,
    return_token_counts: bool = False,
) -> list[str] | tuple[list[str], list[int]]:
    messages = [[{"role": "user", "content": prompt}] for prompt in prompts]
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        padding=True,
        truncation=True,
    ).to(model.device)

    effective_decay_steps = decay_steps if decay_steps is not None else max_new_tokens
    context = (
        steering_hook(
            model,
            steering_vector,
            layer_idx,
            coeff,
            mode=steering_mode,
            schedule=schedule,
            decay_steps=effective_decay_steps,
        )
        if steering_vector is not None
        else null_context()
    )
    with context, torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    prompt_width = inputs["input_ids"].shape[1]
    generated_ids = outputs[:, prompt_width:].cpu()
    decoded = [tokenizer.decode(row, skip_special_tokens=True) for row in generated_ids]

    if not return_token_counts:
        return decoded

    eos_ids = _eos_token_ids(tokenizer)
    token_counts: list[int] = []
    for row in generated_ids.tolist():
        count = len(row)
        for pos, tok in enumerate(row):
            if tok in eos_ids:
                count = pos
                break
        token_counts.append(count)
    return decoded, token_counts


@contextmanager
def null_context() -> Iterator[None]:
    yield
