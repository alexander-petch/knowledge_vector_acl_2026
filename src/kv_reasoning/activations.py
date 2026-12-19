from __future__ import annotations

import torch

from .steering import _hidden_from_output, decoder_layers


def _eos_token_ids(tokenizer) -> set[int]:
    eos = tokenizer.eos_token_id
    if eos is None:
        return set()
    if isinstance(eos, (list, tuple, set)):
        return {int(x) for x in eos}
    return {int(eos)}


def generate_with_average_activations(
    model,
    tokenizer,
    prompts: list[str],
    layer_idx: int,
    max_new_tokens: int = 512,
) -> tuple[list[str], torch.Tensor]:
    """Generation plus masked mean residual activation over real generated-token steps."""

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

    collected: list[torch.Tensor] = []
    state = {"step": 0}

    def hook(_module, _inputs, output):
        hidden = _hidden_from_output(output)
        if state["step"] > 0:
            collected.append(hidden[:, -1, :].detach().float().cpu())
        state["step"] += 1
        return output

    handle = decoder_layers(model)[layer_idx].register_forward_hook(hook)
    try:
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
    finally:
        handle.remove()

    prompt_width = inputs["input_ids"].shape[1]
    generated_ids = outputs[:, prompt_width:].cpu()
    decoded = [tokenizer.decode(row, skip_special_tokens=True) for row in generated_ids]

    hidden_size = model.config.hidden_size
    if not collected:
        return decoded, torch.zeros((len(prompts), hidden_size), dtype=torch.float32)

    stacked = torch.stack(collected, dim=0)  # [num_steps, batch, hidden]
    eos_ids = _eos_token_ids(tokenizer)
    num_steps = stacked.shape[0]

    averaged = []
    for idx, row in enumerate(generated_ids):
        eos_index = None
        if eos_ids:
            for pos, tok in enumerate(row.tolist()):
                if tok in eos_ids:
                    eos_index = pos
                    break
        valid_steps = min(eos_index if eos_index is not None else len(row), num_steps)
        if valid_steps > 0:
            averaged.append(stacked[:valid_steps, idx].mean(dim=0))
        else:
            averaged.append(torch.zeros((hidden_size,), dtype=torch.float32))

    return decoded, torch.stack(averaged, dim=0)
