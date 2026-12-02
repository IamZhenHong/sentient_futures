"""Shared loading and layer-level plumbing for the recurrence minis.

The minis need to run single decoder blocks on residual states they did not
naturally receive (Mini 1: feed layer m's state into layer l; Mini 2: repeat,
skip, swap blocks). ``capture`` runs one normal forward pass and records every
block's input/output plus the extra kwargs (attention mask, rotary embeddings)
the blocks were called with, so ``run_block`` can then call any block on any
state for that prompt.

Model switch (Experiment C): set ``RECUR_MODEL`` (default ``Qwen/Qwen3-4B``).
The lens file, output directory and large-array directory follow from it.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import jlens
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = os.environ.get("RECUR_MODEL", "Qwen/Qwen3-4B")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
LENS_REPO = "neuronpedia/jacobian-lens"


# Neuronpedia's lens directory when it is not just the lower-cased model name.
LENS_DIRS = {
    "meta-llama/Llama-3.1-8B": "llama3.1-8b",
    "meta-llama/Llama-3.1-8B-Instruct": "llama3.1-8b-it",
    "meta-llama/Llama-3.3-70B-Instruct": "llama3.3-70b-it",
    "allenai/Olmo-3-1025-7B": "olmo-3-1025-7b",
    # Gemma 3 base models live in folders without the "-pt" suffix
    **{f"google/gemma-3-{s}-pt": f"gemma-3-{s}" for s in ("1b", "4b", "12b", "27b")},
}


def lens_dir_for(model_name: str) -> str:
    return LENS_DIRS.get(model_name, model_name.split("/")[-1].lower())


def lens_file_for(model_name: str) -> str:
    name = model_name.split("/")[-1]  # e.g. Qwen3-8B
    return f"{lens_dir_for(model_name)}/jlens/Salesforce-wikitext/{name}_jacobian_lens.pt"


LENS_FILE = lens_file_for(MODEL)
SLUG = MODEL.split("/")[-1].lower()  # e.g. qwen3-8b

ROOT_RESULTS = Path(__file__).resolve().parent.parent / "results"
# The 29 Oct outputs stay where they are (results/); this round writes to
# results/round2/<model>/. RECUR_RESULTS overrides (e.g. to rerun old layouts).
RESULTS = Path(os.environ.get("RECUR_RESULTS", ROOT_RESULTS / "round2" / SLUG))
# Large arrays (Mini 1 updates, Mini 4 Jacobians, residual statistics) live on
# the pod's network volume and are never copied back.
BIG = Path(os.environ.get("BIG_DIR", "/workspace/big")) / SLUG
POOL_PROMPTS = ROOT_RESULTS / "prompts.json"  # the 29 Oct Qwen3-4B prompt set


def latest_cache(prefix: str) -> Path:
    """The cached array ``BIG/<prefix>_<N>.pt`` with the largest N."""
    found = sorted(BIG.glob(f"{prefix}_*.pt"), key=lambda q: int(q.stem.rsplit("_", 1)[1]))
    assert found, f"no {prefix}_*.pt in {BIG}: run the step that creates it first"
    return found[-1]


def prompts_file() -> Path:
    """This model's refiltered prompt set (build_prompts.py refilter), else the pool."""
    own = RESULTS / "prompts.json"
    return own if own.exists() else POOL_PROMPTS

# The lens was fitted on positions >= 16 only (jlens SKIP_FIRST_N_POSITIONS),
# so short factual prompts get a fixed prefix that pushes the answer position
# past the attention-sink region.
PREFIX = (
    "Complete each sentence with the correct fact.\n"
    "The capital of Japan is Tokyo.\n"
    "The Eiffel Tower is located in Paris.\n"
    "Albert Einstein was born in Germany.\n"
)


def load(model_name: str = MODEL, lens_file: str | None = LENS_FILE, device: str = DEV, **model_kwargs):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    hf_model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16, device_map=device, **model_kwargs
    )
    model = jlens.from_hf(hf_model, tokenizer)
    if lens_file and os.environ.get("RECUR_LENS_PATH"):  # local tests: a lens file on disk
        lens_file_path = os.environ["RECUR_LENS_PATH"]
    else:
        lens_file_path = hf_hub_download(LENS_REPO, lens_file) if lens_file else None
    lens = jlens.JacobianLens.load(lens_file_path) if lens_file_path else None
    return hf_model, model, lens


@dataclass
class Trace:
    """One prompt's forward pass.

    ``states[i]`` is the residual entering block ``i`` (``states[0]`` is the
    embedding output, ``states[n_layers]`` the last block's output), each
    ``[1, seq, d_model]``. ``block_kwargs`` are the non-hidden-state kwargs
    block 0 was called with; ``layer_kwargs[i]`` are block i's own. They are the
    same for every block in Qwen3 and Llama, but Gemma 3 (and OLMo 3) give
    local- and global-attention layers different rotary embeddings and masks,
    so a block must be rerun with its own kwargs (``kwargs_for``).
    """

    input_ids: torch.Tensor
    states: list[torch.Tensor]
    block_kwargs: dict
    layer_kwargs: list[dict] | None = None


def kwargs_for(trace: Trace, block: int) -> dict:
    """The kwargs block ``block`` was called with in the captured forward pass."""
    return trace.layer_kwargs[block] if trace.layer_kwargs is not None else trace.block_kwargs


@torch.no_grad()
def capture(model, input_ids: torch.Tensor) -> Trace:
    layers = model.layers
    inputs: dict[int, torch.Tensor] = {}
    outputs: dict[int, torch.Tensor] = {}
    kwargs_seen: dict[int, dict] = {}

    def pre_hook(i):
        def hook(module, args, kwargs):
            inputs[i] = args[0] if args else kwargs["hidden_states"]
            kwargs_seen[i] = {k: v for k, v in kwargs.items() if k != "hidden_states"}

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
    return Trace(input_ids=input_ids, states=states, block_kwargs=kwargs_seen[0],
                 layer_kwargs=[kwargs_seen[i] for i in range(n)])


@torch.no_grad()
def run_block(model, trace: Trace, block: int, hidden: torch.Tensor) -> torch.Tensor:
    """Run decoder block ``block`` on ``hidden`` ``[B, seq, d_model]`` using the
    trace's mask and rotary embeddings (they broadcast over B)."""
    out = model.layers[block](hidden, **kwargs_for(trace, block))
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

    handles = [w.register_forward_hook(grab) for w in update_writers(layer)]
    try:
        out = run_block(model, trace, block, hidden)
    finally:
        for h in handles:
            h.remove()
    return out, parts[0] + parts[1]


def update_writers(layer) -> tuple:
    """The two modules whose outputs a block adds to the residual stream:
    attention and MLP for pre-norm blocks (Qwen3, Llama); the post-attention
    and post-feedforward norms for blocks that normalise each sublayer's
    output before adding it (Gemma 2/3, OLMo 2/3). Qwen3/Llama also have a
    ``post_attention_layernorm``, but it is the MLP's input norm, so the test
    is ``post_feedforward_layernorm``."""
    if hasattr(layer, "post_feedforward_layernorm"):
        return layer.post_attention_layernorm, layer.post_feedforward_layernorm
    return layer.self_attn, layer.mlp


def norm_scale(norm) -> torch.Tensor:
    """The per-coordinate gain of an RMSNorm, fp32: Gemma's RMSNorm multiplies
    by (1 + weight), the others by weight."""
    w = norm.weight.float()
    return 1.0 + w if type(norm).__name__.startswith("Gemma") else w


def layer_types(model) -> list[str] | None:
    """Per-layer attention type (e.g. Gemma 3's sliding_attention /
    full_attention), or None when every layer is the same."""
    cfg = model._hf_model.config.get_text_config()
    types = getattr(cfg, "layer_types", None)
    return list(types) if types and len(set(types)) > 1 else None


def update_output(layer, x, block_kwargs):
    """The block's update f(x) = attn + MLP outputs, differentiable (no
    no_grad). Differentiating f rather than x + f keeps the identity (which
    bf16 rounds at ~2^-7) out of the gradient, so small update-Jacobian
    entries survive. Works under forward-mode AD too."""
    parts = []
    grab = lambda module, args, output: parts.append(output if torch.is_tensor(output) else output[0])
    handles = [w.register_forward_hook(grab) for w in update_writers(layer)]
    try:
        layer(x, **block_kwargs)
    finally:
        for h in handles:
            h.remove()
    return parts[0] + parts[1]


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

    name = MODEL.split("/")[-1]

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
    gamma = norm_scale(model._final_norm)
    return W_U, gamma


def lens_for_state(lens, m: int, n_layers: int, convention: str):
    """The J-lens matrix used for block m under ``convention``, or None for the
    identity.

    jlens's ``J_l`` maps the *output* of block l (= ``states[l+1]``) to the last
    block's output, so the matching lens for ``states[m]`` is ``J_{m-1}``
    (``"fixed"``; ``states[0]``, the embedding output, gets ``J_0``, the
    nearest). ``"legacy"`` is ``J_m``: the lens at block m's *output*, which is the
    right one for reading block m's update (an update is written at the
    block's output), so Minis 1 and 4 and Experiment A use it; the name is
    historical (it was first thought one block too deep, corrected 4 Nov).
    ``"fixed"`` (``J_{m-1}``) is for directions that perturb the residual
    entering block m (Experiment B).
    """
    if convention == "legacy":
        j = m
    elif convention == "fixed":
        j = max(m - 1, 0)
    else:
        raise ValueError(convention)
    if j >= n_layers - 1:  # the last block's output: identity
        return None
    return lens.jacobians.get(j)


from bands import band_means, bands, floor_to_tied  # noqa: E402,F401  (numpy-only, Mac-runnable)


def token_log_counts(tokenizer, vocab_size: int, n_tokens: int = 3_000_000) -> torch.Tensor:
    """log(1 + count) of every token id over the first ~``n_tokens`` tokens of
    WikiText-103 (train): the token-frequency covariate (Experiment A0) and the
    matching variable for non-workspace directions (Experiment B Step 4).
    Cached on the volume."""
    path = BIG / "token_log_counts.pt"
    if path.exists():
        return torch.load(path)
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
    counts = torch.zeros(vocab_size, dtype=torch.float64)
    total, batch = 0, []
    for rec in ds:
        if rec["text"].strip():
            batch.append(rec["text"])
        if len(batch) == 1000:
            ids = [i for s in tokenizer(batch, add_special_tokens=False)["input_ids"] for i in s]
            counts += torch.bincount(torch.tensor(ids), minlength=vocab_size)[:vocab_size].double()
            total += len(ids)
            batch = []
            if total >= n_tokens:
                break
    log_counts = torch.log1p(counts)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(log_counts, path)
    return log_counts


def release(*objs) -> None:
    """Drop a model's GPU memory before an analysis that needs the room (the
    27B/32B weights plus the [n, d, d] lens/Jacobian arrays do not fit on one
    80 GB card together). Moves every given module to the meta device (no storage)."""
    import gc

    for o in objs:
        if isinstance(o, torch.nn.Module):
            o.to("meta")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def unit(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def seed_everything(seed: int = 0) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
