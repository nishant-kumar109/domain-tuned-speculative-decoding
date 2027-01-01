"""Merge a LoRA adapter into its base model.

Done by hand because v0's adapters were saved by a newer PEFT than the one that loaded
them. Plain LoRA is one formula, W + (alpha / r) * B @ A. Anything else is refused.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from safetensors.torch import load_file

KEY = re.compile(r"^base_model\.model\.(.+)\.lora_(A|B)(?:\.default)?\.weight$")
UNSUPPORTED = (
    "use_dora", "use_rslora", "modules_to_save", "rank_pattern", "alpha_pattern", "fan_in_fan_out",
)


def read_adapter(folder: Path) -> tuple[dict, dict[str, dict[str, torch.Tensor]], dict]:
    """Return the scale and weights of an adapter, plus a summary for the manifest."""
    folder = Path(folder)
    config = json.loads((folder / "adapter_config.json").read_text())
    used = [k for k in UNSUPPORTED if config.get(k)]
    if config.get("peft_type") != "LORA" or config.get("bias", "none") != "none" or used:
        raise ValueError(f"{folder}: not a plain LoRA adapter {used}")

    tensors = load_file(folder / "adapter_model.safetensors")
    layers: dict[str, dict[str, torch.Tensor]] = {}
    for name, tensor in tensors.items():
        match = KEY.match(name)
        if not match:
            raise ValueError(f"{folder}: unexpected tensor {name}")
        layers.setdefault(match[1], {})[match[2]] = tensor
    for name, parts in layers.items():
        if set(parts) != {"A", "B"} or parts["A"].shape[0] != config["r"]:
            raise ValueError(f"{folder}: {name} is incomplete or has the wrong rank")
    if not layers:
        raise ValueError(f"{folder}: no LoRA weights")

    summary = {
        "r": config["r"],
        "lora_alpha": config["lora_alpha"],
        "target_modules": sorted({n.rsplit(".", 1)[-1] for n in layers}),
        "base_model": config.get("base_model_name_or_path"),
        "parameters": sum(t.numel() for t in tensors.values()),
        "dtypes": sorted({str(t.dtype) for t in tensors.values()}),
    }
    return config, layers, summary


@torch.no_grad()
def merge_adapter(model, folder: Path) -> dict:
    """Merge in place. Call before converting the model to half precision."""
    config, layers, summary = read_adapter(folder)
    scale = config["lora_alpha"] / config["r"]
    for name, parts in layers.items():
        weight = model.get_submodule(name).weight
        delta = scale * (parts["B"].to(weight) @ parts["A"].to(weight))
        if delta.shape != weight.shape:
            raise ValueError(f"{name}: adapter shape {tuple(delta.shape)} != {tuple(weight.shape)}")
        weight.add_(delta)
    return summary
