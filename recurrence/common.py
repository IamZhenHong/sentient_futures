"""Shared loading and layer-level plumbing for the recurrence minis.

The minis need to run single decoder blocks on residual states they did not
naturally receive (Mini 1: feed layer m's state into layer l; Mini 2: repeat,
skip, swap blocks). ``capture`` runs one normal forward pass and records every
block's input/output plus the extra kwargs (attention mask, rotary embeddings)
the blocks were called with, so ``run_block`` can then call any block on any
state for that prompt.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import jlens
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-4B"
LENS_REPO = "neuronpedia/jacobian-lens"
LENS_FILE = "qwen3-4b/jlens/Salesforce-wikitext/Qwen3-4B_jacobian_lens.pt"

RESULTS = Path(__file__).resolve().parent.parent / "results"

# The lens was fitted on positions >= 16 only (jlens SKIP_FIRST_N_POSITIONS),
# so short factual prompts get a fixed prefix that pushes the answer position
# past the attention-sink region.
PREFIX = (
    "Complete each sentence with the correct fact.\n"
    "The capital of Japan is Tokyo.\n"
    "The Eiffel Tower is located in Paris.\n"
    "Albert Einstein was born in Germany.\n"
)


def load(model_name: str = MODEL, lens_file: str | None = LENS_FILE):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    hf_model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16, device_map="cuda"
    )
    model = jlens.from_hf(hf_model, tokenizer)
    lens = (
        jlens.JacobianLens.load(hf_hub_download(LENS_REPO, lens_file))
        if lens_file
        else None
    )
    return hf_model, model, lens


@dataclass
class Trace:
    """One prompt's forward pass.

    ``states[i]`` is the residual entering block ``i`` (``states[0]`` is the
    embedding output, ``states[n_layers]`` the last block's output), each
    ``[1, seq, d_model]``. ``block_kwargs`` are the non-hidden-state kwargs
    every block was called with.
    """

    input_ids: torch.Tensor
    states: list[torch.Tensor]
    block_kwargs: dict


@torch.no_grad()
def capture(model, input_ids: torch.Tensor) -> Trace:
    layers = model.layers
    inputs: dict[int, torch.Tensor] = {}
    outputs: dict[int, torch.Tensor] = {}
    kwargs_seen: dict = {}

    def pre_hook(i):
        def hook(module, args, kwargs):
            inputs[i] = args[0] if args else kwargs["hidden_states"]
            if i == 0:
                kwargs_seen.update(
                    {k: v for k, v in kwargs.items() if k != "hidden_states"}
                )

        return hook

    def post_hook(i):
        def hook(module, args, kwargs, output):
            outputs[i] = output if torch.is_tensor(output) else output[0]

        return hook

    handles = []
    for i, block in enumerate(layers):
        handles.append(block.register_forward_pre_hook(pre_hook(i), with_kwargs=True))
        handles.append(block.register_forward_hook(post_hook(i), with_kwargs=True))
    try:
        model.forward(input_ids)
    finally:
        for h in handles:
            h.remove()

    n = len(layers)
    states = [inputs[0]] + [outputs[i] for i in range(n)]
    return Trace(input_ids=input_ids, states=states, block_kwargs=kwargs_seen)


@torch.no_grad()
def run_block(model, trace: Trace, block: int, hidden: torch.Tensor) -> torch.Tensor:
    """Run decoder block ``block`` on ``hidden`` ``[B, seq, d_model]`` using the
    trace's mask and rotary embeddings (they broadcast over B)."""
    out = model.layers[block](hidden, **trace.block_kwargs)
    return out if torch.is_tensor(out) else out[0]


@torch.no_grad()
def run_block_update(
    model, trace: Trace, block: int, hidden: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``run_block`` plus the block's update (attention + MLP outputs, fp32) as
    computed before it is added to the residual. Taking ``out - hidden`` in
    bf16 instead would lose most of the update's precision to cancellation."""
    layer = model.layers[block]
    parts: list[torch.Tensor] = []

    def grab(module, args, output):
        parts.append((output if torch.is_tensor(output) else output[0]).float())

    handles = [layer.self_attn.register_forward_hook(grab), layer.mlp.register_forward_hook(grab)]
    try:
        out = run_block(model, trace, block, hidden)
    finally:
        for h in handles:
            h.remove()
    return out, parts[0] + parts[1]


@torch.no_grad()
def run_sequence(model, trace: Trace, blocks: list[int], start: int = 0) -> torch.Tensor:
    """Run ``trace.states[start]`` through ``blocks`` in order; returns the
    final residual ``[1, seq, d_model]``."""
    hidden = trace.states[start]
    for b in blocks:
        hidden = run_block(model, trace, b, hidden)
    return hidden


class QwenBackend:
    """The block-level interface Minis 2 and 3 share across models."""

    name = "Qwen3-4B"

    def __init__(self, with_lens: bool = False):
        self.hf_model, self.model, self.lens = load(lens_file=LENS_FILE if with_lens else None)
        self.n_layers = self.model.n_layers
        self.d_model = self.model.d_model

    def encode(self, item: dict) -> tuple[torch.Tensor, int]:
        """Token ids and the answer position."""
        return self.model.encode(item["text"]), -1

    def capture(self, input_ids: torch.Tensor) -> Trace:
        return capture(self.model, input_ids)

    def run_block(self, trace: Trace, block: int, hidden: torch.Tensor) -> torch.Tensor:
        return run_block(self.model, trace, block, hidden)

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.model.unembed(hidden)


def concept_readout(model) -> tuple[torch.Tensor, torch.Tensor]:
    """Linear part of the unembed: logits ~= W_U diag(gamma) x (the final RMSNorm
    scale is dropped, which only rescales). Returns ``(W_U, gamma)`` in fp32."""
    W_U = model._lm_head.weight.float()
    gamma = model._final_norm.weight.float()
    return W_U, gamma
