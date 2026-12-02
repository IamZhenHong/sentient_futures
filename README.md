# Do language-model layers repeat an operation? Code and results

Code, prompt sets and per-model results for a study of **emergent algorithmic recurrence** in ordinary transformer language models. Every layer of these models has its own weights. The question is whether the middle layers nevertheless end up doing the same operation over and over, the way a weight-tied or looped network does by construction.

The study tests 13 open-weight models: Qwen3 1.7B–32B, Gemma 3 (instruction-tuned) 270M–27B, Llama-3.1-8B (base and Instruct) and Llama-3.3-70B-Instruct. Two networks serve as references where recurrence is built in: ALBERT-xxlarge-v2 (one weight-tied block) and Huginn-0125 (a looped 4-layer core). Comparisons are read through pre-fitted Jacobian lenses (J-lenses) from Neuronpedia.

## Paper ↔ code

The code predates the paper and uses the project's working names: "Minis" 1–4 (round 1), Experiments A0/A/B/C (round 2), the scale-up (round 3) and the main test of round 4.

| Paper | Working name | Script(s) in `recurrence/` |
|---|---|---|
| Prompts (§2.2) | prompt pool, refilter | `build_prompts.py` |
| Experiment 1: same-input similarity | Mini 1 | `mini1_layer_similarity.py` |
| Experiment 2: repeat, skip, swap | Mini 2 | `mini2_repeat_skip_swap.py` |
| Experiment 3: Jacobian similarity | Mini 4 | `mini4_one_step_jacobian.py` |
| Weight comparison | raw-weight baseline | `raw_weight_baseline.py`, `mlp_weight_check.py`, `mlp_weight_check2.py` |
| Weight-tied reference (ALBERT) | Mini 3 | `mini3_tied_control.py`, `albert_checks.py` |
| Follow-up 1: recurrence in a subset of prompts | Experiment A0 | `expA0_selectivity.py` |
| Follow-up 2: outlier directions | Experiment A | `expA_housekeeping.py`, `diag_projection_check.py`, `erase_check.py` |
| Follow-up 3: the answer direction | Experiment B | `expB_answer_direction.py` |
| Follow-up 4: uniform damping | shrinkage test | `shrink_check.py`, `shrink_round3.sh` |
| Follow-up 5: lens-weighted directions | follow-up 3 | `readout_check.py` |
| Settling depth (ordinary models) | trajectory study | `trajectory.py`, `trajectory_cross_model.py`, `settling_features.py`, `trajectory_shapes.py` |
| Settling (Huginn, looped reference) | follow-up 4 | `looped_trajectory.py`, `huginn_settling.py` |
| Model size and family (§3.5) | round 3 | `run_round3.sh`, `make_report_round3.py` |
| Experiment 4: direction-independent similarity | round 4 main test | `dirblind.py`, `r4_main_test.py`, `r4_huginn.py`, `r4_report.py` |
| Bootstrap confidence intervals | — | `bootstrap_ci.py` |
| Figures 1–4 | — | `figures/scripts/fig*.py` |

Shared code: `common.py` (model loading, J-lens, concept-space readout) and `bands.py` (depth bands and the floor-to-ceiling score). Checks of the machinery: `sanity_check.py`, `replay_check.py`, `regression_check.py`, `lens_depth_check.py`, `smoke_test.sh`.

Some scripts in round 4 were built and smoke-tested but not used for the paper. The two-step probe (`r4_two_step.py`, with `results/round4/twohop_items.json`) and the back-patching side check (`r4_side_loop.py`) were dropped after the smoke run; see `RESULTS_ROUND4.md`.

## Where the numbers are

| Paper item | File |
|---|---|
| Table 1 (prompt counts) | `results/prompts.json` (Qwen3-4B); `results/round{2,3}/<model>/prompts.json` for the others |
| Table 2 (Exp. 1, Qwen3-4B) | `results/mini1/mini1_summary.json`; intervals in `results/ci/bootstrap_ci.json` |
| Table 3 (Exp. 2, Qwen3-4B) | `results/mini2/mini2_summary.json`; intervals in `results/ci/bootstrap_ci.json` |
| Table 4 (all 13 models) | `results/round3/round3_headline.json`; intervals in `results/ci/bootstrap_ci.json` |
| Table 5 (settling) | `results/round2/<model>/trajectory/trajectory_summary.json` |
| Table 6 (Exp. 4) | `results/round4/verdict.json`, per model in `results/round4/<model>/main_test/` |
| Huginn | `results/round2/huginn-0125/`, `results/round4/huginn-0125/` |
| ALBERT | `results/mini3/` |

Each round also has a written report with every headline number and the changes made along the way: `RESULTS.md` (round 1, Qwen3-4B), `RESULTS_ROUND2.md`, `RESULTS_ROUND3.md` and `RESULTS_ROUND4.md`. `PROGRESS.md` is the working log kept during the runs.

Results are kept as summaries (`*.json`), per-prompt or per-layer arrays (`*.npz`), figures (`*.png`) and the run logs (`logs/`). The largest raw arrays (cached updates and Jacobian sums, tens of GB per model) stayed on the GPU machines and are not included. So Experiment 3 and the damping analysis have no per-prompt data here, and the bootstrap intervals cover Experiment 1 for four models and Experiment 2 for all 13.

## Rerunning

**From the saved results (CPU, a few minutes).** These need only `numpy`, `scipy` and `matplotlib`:

```bash
python recurrence/bootstrap_ci.py                 # results/ci/bootstrap_ci.json
for f in figures/scripts/fig*.py; do python "$f"; done   # figures/*.pdf, *.png
python recurrence/make_report_round3.py           # round-3 summary figure
```

The figures use Arial. Where it is not installed, matplotlib falls back to another font with a warning.

**The experiments (GPU).** Everything ran on rented single-GPU machines, from an RTX 4090 (Qwen3-4B, round 1) to a B200 (Llama-3.3-70B), with the image `runpod/pytorch:1.4.1-cu1281-torch280-ubuntu2404` (Python 3.12, torch 2.8.0+cu128). Total compute across the four rounds was roughly US$100 (each report ends with its own cost).

1. `setup_pod.sh` builds the environment (see `requirements.txt`).
2. `download_assets.py` fetches the model and its Neuronpedia J-lens. Set `RECUR_MODEL`, e.g. `Qwen/Qwen3-4B`. Gemma and Llama are gated: accept their licences on Hugging Face and set `HF_TOKEN`.
3. Each round has a driver that runs every step for one model or machine, skips steps already done, and writes outputs under `/workspace/results/`:
   - `recurrence/run_all.sh` (round 1, Qwen3-4B)
   - `recurrence/run_round2.sh 4b|8b|14b|llama`
   - `recurrence/run_round3.sh <hf-model> <n1> <n2> <n4>`
   - `recurrence/run_round4.sh r4 main`

   `recurrence/pod_init.sh <key>` combines steps 1–2 with a smoke test for each machine used. The individual scripts also run on their own; each has its usage in its docstring.

`pod.sh` copies code to such a machine and results back over SSH. It reads the machines from a local `pods.conf`; see `pods.conf.example`. `watchdog.sh` stops an idle machine.

### Versions

The analysis depends on:

- `transformers` 5.22.1
- the `jlens` library ([anthropics/jacobian-lens](https://github.com/anthropics/jacobian-lens)) at commit `581d398613e5602a5af361e1c34d3a92ea82ba8e`

Huginn-0125 does not load under transformers 5. Its steps use a side install of `transformers==4.56.2`, `huggingface_hub==0.35.3` and `tokenizers==0.22.1` on `PYTHONPATH` (see `recurrence/run_round4.sh`). All models ran in bf16 except ALBERT (fp32).

## Data and licences

The code is released under the MIT licence (`LICENSE`). The prompt sets in `results/` are derived from third-party datasets, which keep their own terms:

- **ROME known_1000 and CounterFact** (Meng et al., 2022, *Locating and editing factual associations in GPT*): the source of the factual-completion prompts. known_1000 was downloaded from the ROME project site, and CounterFact via the `NeelNanda/counterfact-tracing` copy on Hugging Face. The ROME code repository is MIT-licensed.
- **TwoHopFact** (Yang et al., 2024, *Do large language models latently perform multi-hop reasoning?*; CC BY 4.0): the source of `results/round4/twohop_items.json`, a sample of 5,105 questions, used only by the dropped two-step probe.
- **WikiText-103** (Merity et al., 2016; CC BY-SA): used for prompts in Experiment 3 and the lens-based analyses. Its text is not redistributed here.

The J-lenses come from Neuronpedia (`neuronpedia/jacobian-lens` on Hugging Face). The models are the public checkpoints under their own licences.

## Note on how the work was done

The code was written and the GPU runs were carried out with an AI coding agent (Claude Code), directed and checked by the authors. `PROGRESS.md` is that agent's log. Some local launch helpers it mentions are not included: these were per-machine launch chains and a GPU-availability poller, small shell loops around `pod.sh`. Every script that computes a reported number is in `recurrence/`.
