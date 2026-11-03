# Recurrence minis: progress log

**Status (29 Oct, 07:45 UTC): all four minis and the raw-weight baseline are done; results in `RESULTS.md`, figures in `results/`. Pod stopped.**

Plan: `~/Downloads/Recurrence in LLMs mini-experiment plan (1).pdf` (Riley signed off 26 Oct; run all four, Mini 1 on the whole model).

## Setup (29 Oct)

- Pod: Runpod RTX 4090 24 GB, `root@47.47.180.127 -p 13842`, started ~02:40 UTC, stopped ~07:45 UTC (~5.1 h). No persistent volume, so results are pulled to `results/` after each step. `watchdog.sh` stops the pod if idle 90 min or after 14 h.
- Model: **Qwen/Qwen3-4B** (36 identical dense layers, d_model 2560). Qwen3.5-4B was rejected because 24 of its 32 layers are linear attention and 8 are full attention, which would put an architecture stripe into every layer comparison. *Tell Riley.*
- Lens: Neuronpedia pre-fitted J-lens `neuronpedia/jacobian-lens/qwen3-4b/jlens/Salesforce-wikitext` (layers 0-34, 479 WikiText prompts), loaded with Anthropic's `jlens` library.
- Files: `setup_pod.sh` (env), `download_assets.py`, `pod.sh push|pull|run`, `recurrence/` (code), `results/` (outputs).

## Sanity check: done

`results/sanity_check.json`
- Hand-running blocks from captured states reproduces the native forward exactly (max diff 0.0), so the layer-swapping machinery is exact.
- J-lens reads the right answer on 10 factual prompts; it surfaces the answer earlier than the logit lens on several (Mount Fuji L16 vs L24, Great Wall L12 vs L25). "Capital of France": ' France' at L24-26, then ' Paris' from L27.
- The lens was fitted on positions >= 16 only, so short prompts get a fixed 3-fact prefix (`common.PREFIX`) to move the answer position out of the attention-sink region. The prefix also fixed 2 of 3 wrong answers.

## Prompt set

- The first three attempts (CounterFact with a shared prefix, then same-relation worked examples, then adding ROME `known_1000`) reported only 1-2% accuracy. **That was a bug in my filter, not the model:** jlens's `forward()` returns the decoder output *after* the final norm, and calling `unembed()` on it applies the norm a second time, which garbles the logits (" the", " F" instead of " Bern", " FIFA"). The native logits get these right. Fixed by reading correctness from `hf_model(...).logits`. The minis themselves were not affected: they unembed the raw last-block output (checked: 50/50 agree with the filter).
- **Final set (`results/prompts.json`):** 1000 prompts the model gets right top-1, out of 1622 single-token items tried (62% accuracy). 783 come from `known_1000`, 217 from CounterFact. They cover 32 relations (cap 60 each; the largest are P178 developer, P27 citizenship, P176 manufacturer and P103 native language), with lengths of 32-87 tokens (median 51). Each prompt is an instruction line, three solved examples of the same relation (held out of the test set), then the test sentence. `prompts_wrong.json` holds the items the model gets wrong.

## Code (all in `recurrence/`, each takes an optional prompt count for smoke tests)

- `common.py`: model + lens loading, `capture` / `run_block` / `run_block_update` (run any block on any residual state for a prompt), `QwenBackend`.
- `mini1_layer_similarity.py`, `raw_weight_baseline.py`, `mini2_repeat_skip_swap.py`, `mini3_tied_control.py` (ALBERT-xxlarge-v2), `mini4_one_step_jacobian.py`.
- Smoke tests passed for Minis 1 and 2. The hooked update (attention + MLP outputs) matches `out - in` with cosine 1.000; it's used instead of `out - in` because bf16 cancellation would lose the update's precision.

### Design notes made while building

- **Mini 1 "concept space"** = cosine of the centred vocabulary-logit change each update causes, read through the J-lens at the depth of the shared input state (metric J_m^T diag(g) W_U^T C W_U diag(g) J_m). Controls: prompt-centred updates (removes any constant direction every block writes) and a shuffled-prompt baseline. The headline heatmap tests each pair (l, l') on both of their natural inputs and averages.
- **Mini 3 (tied control):** for a tied model, two measurements are fixed by construction: same-input update cosine = 1, and "repeat" = the unmodified run. So ALBERT validates the pipeline on those; the informative references are natural-input update similarity, the skip/random floors, and the repeat-vs-skip gap. No J-lens exists for ALBERT, so its Mini 1 is raw-space only.
- **Mini 4** runs on the 4090 (no A100 needed): Jacobians of single blocks are small. It differentiates the update (attention + MLP output), not the block output, because bf16 rounds 1 + u at ~2^-7. It uses WikiText prompts (the lens's fitting distribution) and reports split-half reliability.

## Runs (29 Oct)

- `recurrence/run_parallel.sh` ran Minis 1, 2 and 3 side by side (one mini kept the GPU only ~25% busy), then Mini 4, then `make_report.py`. Wall time ~1.3 h, all steps succeeded. Logs: `results/logs/`.
- Mini 4 redesign before the full run: the planned concept transition P_l U_l P_{l-1}^+ was numerically meaningless (J-lens concept maps have condition number ~1e7 in early layers; 0% of the pseudo-inverse's energy fell on the top 256 concept directions; similarity swung 0.00-0.22 with the cutoff). Replaced with Mini 1's shared-readout cosine plus raw read/write subspace overlaps.
- Mini 4's raw Jacobian sums (1.9 GB, `U_sums_64.pt`) were not copied back (link ~150 KB/s); rerun `mini4_one_step_jacobian.py` (~50 GPU-min) to regenerate.
