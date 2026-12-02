# Recurrence round 3: the original minis across model size

Run 11 Nov 2026. Riley asked whether the round-1 result (no repeated operation in the middle layers) holds across a range of model sizes, since one explanation is that small models have no room for recurrence. Minis 1, 2 and 4 and the raw-weight baseline were run on 9 new models (the 70B on a later pod the same day) and combined with the 4 models from rounds 1 and 2 (Qwen3-4B/8B/14B, Llama-3.1-8B). Mini 3 is the ALBERT tied-weight reference and is the same for every model, so it was not rerun.

Numbers are in `results/round3/<model>/`, the table below is from `recurrence/make_report_round3.py` (`results/round3/round3_headline.json`), and `results/round3/scale_round3.png` is the one-page figure.

## Headline

**No mini moves toward recurrence as models get bigger, from 270M to 70B parameters, in three families: Qwen3 1.7B–32B, Gemma 3 270M–27B and Llama 3 8B–70B.**

- **Mini 1:** in the middle layers, blocks given the same input make updates that sit 1–6% of the way from the shuffled-prompt floor to a tied model, in every model. The largest models are at the low end: Qwen3-32B 4%, Gemma-3-27B 3%, Llama-3.3-70B 4%.
- **Mini 2:** in every model, repeating a layer in place of its neighbour does more damage than skipping that neighbour. The middle-band skip/repeat KL ratio is 0.43–0.70; repeat would win above 1. In windows of four, repeat falls *further* behind skip as models grow: repeat costs 2.6× skip at Qwen 1.7B and 11× at 32B, and 10× at Llama 8B and 14× at 70B.
- **Mini 4:** concept-space Jacobian similarity is flat from 4B to 32B in Qwen (0.24 / 0.20 / 0.21 / 0.21) and flat from 1B to 27B in Gemma (0.05–0.08). Qwen3-1.7B (0.07) is lower than larger Qwens, a step at the small end rather than a trend. In Llama it goes *down* from 8B to 70B (0.25 → 0.18).
- **Mini 4's family and size differences are the uniform damping found in round 2, not shared computation.** Blocks shrink the residual uniformly by about 25%; that accounts for 26–31% of the update Jacobian in Qwen ≥ 4B and Llama-8B, 21% in Llama-70B, but only 0–10% in Gemma and Qwen3-1.7B. With it removed, raw-space similarity is 0.03–0.12 in every model measured.
- **Instruction tuning changes nothing measurable.** Llama-3.1-8B base and instruct agree on every mini (Mini 1 6% vs 5%; Mini 4 0.254 vs 0.244; raw-weight products within 0.001). So Llama-3.3-70B-Instruct against Llama-3.1-8B-Instruct is a clean size step.
- **Gemma's mixed attention does not drive its numbers.** Concept-space similarity of local–local and mixed layer pairs agree at every size (27B: 0.033 vs 0.034).
- **The one quantity that rose with size, Qwen's raw MLP weight-product cosine (0.07 → 0.40 from 1.7B to 32B), is an identity-like part, not shared computation.** Every layer's product W_down W_up contains a c·I component, a content-free part like the uniform damping in Mini 4, and its share grows from 26% to 34% (4B → 32B). Without it the cosine is flat at 0.09–0.11 from 4B to 32B, the same range as Llama (0.07) and Gemma (0.06–0.11). It is not the large residual coordinates: removing up to 64 of them changes nothing (see Follow-up). Llama goes the other way: 0.35 at 8B, 0.21 at 70B (identity part 32% → 21%; without it 0.07 → 0.03).
- **One weight measure does rise in Llama, unexplained: raw QK similarity** (middle band 0.24 at 8B → 0.38 at 70B; early, late and adjacent pairs also up). In Qwen and Gemma QK falls or stays flat with size (Qwen 0.21 → 0.12, Gemma 0.17 → 0.12). The functional measures (Minis 1, 2, 4) do not rise in Llama, so whatever the QK products share does not show up as shared computation. The MLP-style check (large coordinates, identity part) has not been run on QK; Llama's attention-sink dimensions are the obvious candidate.

## Table

Middle band = middle third of depth; early-middle = 1/6 to 0.62 of depth (`bands.py`, as in round 2). Floor-to-tied: 0 = shuffled-prompt floor, 1 = tied model.

| | Gemma-3-270M-it | Gemma-3-1B-it | Qwen3-1.7B | Qwen3-4B | Gemma-3-4B-it | Llama-3.1-8B | Llama-3.1-8B-Instruct | Qwen3-8B | Gemma-3-12B-it | Qwen3-14B | Gemma-3-27B-it | Qwen3-32B | Llama-3.3-70B-Instruct |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| layers | 18 | 26 | 28 | 36 | 34 | 32 | 32 | 36 | 48 | 40 | 62 | 64 | 80 |
| prompts correct (Mini 1 used) | 545 (545) | 635 (635) | 760 (760) | 991 (1000) | 882 (882) | 936 (936) | 892 (892) | 903 (903) | 902 (902) | 901 (901) | 888 (600) | 880 (600) | 898 (400) |
| Mini 1 concept, middle (floor) | 0.007 (0.001) | 0.067 (0.036) | 0.109 (0.065) | 0.070 (0.017) | 0.090 (0.051) | 0.116 (0.064) | 0.109 (0.059) | 0.098 (0.045) | 0.056 (0.019) | 0.104 (0.047) | 0.032 (0.001) | 0.058 (0.020) | 0.123 (0.087) |
| **Mini 1 floor-to-tied** | 1% | 3% | 5% | 5% | 4% | 6% | 5% | 6% | 4% | 6% | 3% | 4% | 4% |
| Mini 1 raw, middle | 0.433 | 0.465 | 0.102 | 0.113 | 0.638 | 0.080 | 0.084 | 0.104 | 0.412 | 0.102 | 0.279 | 0.055 | 0.034 |
| Mini 2 KL repeat / skip / swap (k=2) | 2.540 / 1.784 / 2.458 | 0.901 / 0.485 / 0.377 | 0.290 / 0.184 / 0.107 | 0.172 / 0.098 / 0.066 | 0.226 / 0.097 / 0.066 | 0.172 / 0.077 / 0.054 | 0.206 / 0.113 / 0.081 | 0.099 / 0.052 / 0.029 | 0.121 / 0.067 / 0.042 | 0.069 / 0.036 / 0.023 | 0.092 / 0.050 / 0.030 | 0.049 / 0.025 / 0.012 | 0.034 / 0.017 / 0.008 |
| **Mini 2 skip/repeat KL, k=2 / k=4** | 0.70 / 0.59 | 0.54 / 0.35 | 0.63 / 0.38 | 0.57 / 0.15 | 0.43 / 0.23 | 0.45 / 0.10 | 0.55 / 0.14 | 0.53 / 0.10 | 0.56 / 0.24 | 0.53 / 0.08 | 0.54 / 0.29 | 0.50 / 0.09 | 0.50 / 0.07 |
| **Mini 4 concept / raw, early-middle** | -0.008 / 0.027 | 0.061 / 0.116 | 0.069 / 0.149 | 0.244 / 0.389 | 0.065 / 0.109 | 0.254 / 0.349 | 0.244 / 0.347 | 0.200 / 0.322 | 0.076 / 0.080 | 0.213 / 0.342 | 0.054 / 0.064 | 0.213 / 0.335 | 0.183 / 0.229 |
| Mini 4 prompts, split-half r | 64, 1.00 | 64, 1.00 | 64, 1.00 | 64, 1.00 | 64, 1.00 | 64, 1.00 | 64, 1.00 | 64, 1.00 | 64, 1.00 | 64, 1.00 | 32, 0.99 | 32, 1.00 | 32, 1.00 |
| Damping tau (share of Jacobian), early-middle | -0.12 (0%) | -0.19 (5%) | -0.14 (10%) | -0.27 (31%) | -0.15 (2%) | -0.26 (31%) | -0.26 (31%) | -0.23 (26%) | -0.15 (3%) | -0.21 (29%) | – | – | -0.12 (21%) |
| Mini 4 raw: with → without damping | 0.027 → 0.026 | 0.116 → 0.083 | 0.149 → 0.079 | 0.382 → 0.116 | 0.109 → 0.091 | 0.349 → 0.070 | 0.347 → 0.070 | 0.315 → 0.091 | 0.080 → 0.056 | 0.341 → 0.092 | – | – | 0.228 → 0.051 |
| Mini 4 concept: with → without damping | -0.008 → 0.049 | 0.061 → 0.117 | 0.069 → 0.119 | 0.238 → 0.252 | 0.065 → 0.135 | 0.254 → 0.163 | 0.244 → 0.165 | 0.195 → 0.176 | 0.076 → 0.120 | 0.213 → 0.168 | – | – | 0.183 → 0.069 |
| Raw weights OV / QK / MLP, middle | 0.043 / 0.170 / 0.098 | 0.062 / 0.166 / 0.194 | 0.061 / 0.214 / 0.068 | 0.072 / 0.204 / 0.331 | 0.066 / 0.142 / 0.187 | 0.042 / 0.239 / 0.354 | 0.042 / 0.239 / 0.353 | 0.072 / 0.171 / 0.282 | 0.066 / 0.193 / 0.150 | 0.079 / 0.157 / 0.359 | 0.062 / 0.115 / 0.157 | 0.050 / 0.122 / 0.400 | 0.023 / 0.376 / 0.208 |

Rounds 1–2 rows (Qwen3-4B/8B/14B, Llama-3.1-8B) are the existing results; their raw-weight rows are new (the baseline had only been run on 4B). Damping rows for Qwen3-4B/8B/14B and Llama-3.1-8B are round 2's follow-up 1; for 27B and 32B it was not run (see Not run). For Llama-3.3-70B it ran on the pod right after Mini 4.

## Follow-up: Qwen's rising MLP weight similarity is an identity-like part

`mlp_weight_check.py` and `mlp_weight_check2.py` (A100, 11 models, $0.52; Llama-3.3-70B on its own pod). Middle band, MLP product M = W_down W_up diag(g) as in the raw-weight baseline.

| | cosine | no norm gains | drop top-64 coords (by activation / weight energy / random) | largest coord / median RMS | identity part c·I: share of ‖M‖² | cosine without c·I | c·I's contribution to the cosine |
|---|---|---|---|---|---|---|---|
| Qwen3-1.7B | 0.068 | 0.065 | 0.064 / 0.063 / 0.068 | 41× | 4% | 0.053 | 0.017 |
| Qwen3-4B | 0.331 | 0.314 | 0.337 / 0.340 / 0.336 | 37× | 26% | **0.108** | 0.254 |
| Qwen3-8B | 0.282 | 0.266 | 0.285 / 0.287 / 0.285 | 58× | 23% | **0.086** | 0.218 |
| Qwen3-14B | 0.359 | 0.342 | 0.362 / 0.363 / 0.361 | 68× | 30% | **0.102** | 0.289 |
| Qwen3-32B | 0.400 | 0.385 | 0.405 / 0.406 / 0.402 | 46× | 34% | **0.102** | 0.334 |
| Llama-3.1-8B | 0.354 | 0.349 | 0.358 / 0.358 / 0.357 | 23× | 32% | 0.068 | 0.309 |
| Llama-3.3-70B-Instruct | 0.208 | 0.198 | 0.209 / 0.210 / 0.209 | 27× | 21% | 0.029 | 0.187 |
| Gemma-3-1B | 0.194 | 0.235 | 0.218 / 0.226 / 0.202 | 318× | 10% | 0.114 | 0.091 |
| Gemma-3-4B | 0.187 | 0.266 | 0.230 / 0.241 / 0.199 | 1028× | 9% | 0.111 | 0.085 |
| Gemma-3-12B | 0.150 | 0.289 | 0.236 / 0.252 / 0.151 | 1175× | 10% | 0.065 | 0.092 |
| Gemma-3-27B | 0.157 | 0.266 | 0.229 / 0.242 / 0.158 | 735× | 12% | 0.060 | 0.104 |

- **My first guess was wrong.** Qwen's similarity is not carried by its large residual coordinates: removing the top 1–64 (ranked by activation RMS or by weight energy) leaves it unchanged, the same as removing random coordinates, and the outlier size does not track the trend (37× / 58× / 68× / 46×). The norm gains contribute only ~0.015.
- **It is the diagonal, and almost all of that is uniform.** The identity part c·I (c = tr M / d) carries 23–34% of each Qwen ≥ 4B product's energy and accounts for 0.22–0.33 of the 0.28–0.40 cosine. Off the diagonal the products are no more alike than in any other model (0.036–0.045).
- **The trend with size is that share growing** (26% → 34% from 4B to 32B), while everything else stays flat. In Llama the share shrinks from 8B to 70B (32% → 21%) and the cosine with it (0.35 → 0.21). The weight product leaves out the gate, so the sign of c (positive here) does not translate directly into the damping sign of the Jacobians; both are content-free components every layer shares.
- **In Gemma the large coordinates work the other way**: one coordinate up to 1175× the median, which the layers treat *differently*; removing it raises the cosine (12B: 0.150 → 0.233). Gemma's identity part is smaller (9–12%).

## Gemma: local versus global attention layers

Gemma 3 has five sliding-window (local) layers to every full-attention (global) layer. Our prompts (≤ 128 tokens) are shorter than the window (512–1024), so both types see the same tokens and differ only in positional encoding (RoPE base 10k vs 1M). Middle-band pairs split by type (number of pairs in brackets):

| | Mini 1 concept: local–local / mixed / global–global | Mini 4 concept (early-middle): local–local / mixed / global–global |
|---|---|---|
| Gemma-3-1B | 0.070 (56) / 0.057 (16) / – | 0.059 (110) / 0.065 (44) / 0.112 (2) |
| Gemma-3-4B | 0.084 (72) / 0.104 (36) / 0.085 (2) | 0.062 (182) / 0.073 (56) / 0.104 (2) |
| Gemma-3-12B | 0.057 (156) / 0.050 (78) / 0.098 (6) | 0.084 (342) / 0.058 (152) / 0.064 (12) |
| Gemma-3-27B | 0.033 (306) / 0.034 (108) / -0.007 (6) | 0.058 (552) / 0.045 (240) / 0.044 (20) |

No consistent difference between pair types; global–global has too few pairs to read. In raw space Mini 1 is high in Gemma (0.28–0.64) for all pair types, which concept space removes (see Caveats).

## Pipeline checks (new for round 3)

| Check | Result |
|---|---|
| Replay: running every block from the embedding with its own captured kwargs reproduces the native forward pass | **Exact (max diff 0.0)** on all 9 new models |
| Hooked update = out − in | Worst cosine ≥ 0.988 on every model, mean ≥ 0.9988 where recorded (Gemma via the post-norm outputs) |
| Final-norm gain used by the concept readout | Relative error ≤ 0.003 (Gemma: 1 + w) |
| J-lens readout of the second-to-last block agrees with the model's top-1 | 2–4 of 4 prompts (Llama-3.1-8B-Instruct 2, Gemma 270M/1B 3, the rest 4) |
| Smoke run of Minis 1, 2, 4 at tiny counts before each full run | Passed on every model |
| CPU tests on tiny random Qwen3 / Gemma 3 models | Old code (block 0's kwargs for every block) replays Gemma wrongly (max diff 2.0 / 6.9); new code exact; Qwen3 identical either way; Mini 4's chunked estimator matches an explicit Jacobian to 1e-7 |

## Changes from the plan, and why

1. **Gemma instruct (`-it`) at every size.** Our Qwen3 checkpoints are the post-trained releases (Neuronpedia has lenses only for those), so `-it` matches Qwen. Llama-3.1-8B-Instruct was added so that 8B base vs instruct measures the instruction-tuning effect.
2. **Per-layer block kwargs.** `capture` used to give every block the kwargs block 0 was called with. That is harmless for Qwen3 and Llama (all layers identical) but would have run Gemma's global layers with local positional encoding without any error. Each block now runs with its own kwargs.
3. **Post-norm updates.** Gemma normalises each sublayer's output before adding it to the residual, so the update is read from `post_attention_layernorm` / `post_feedforward_layernorm`, and the norm gain is 1 + w.
4. **Fewer prompts on 27B and 32B** (Mini 1 600, Mini 2 250, Mini 4 32, instead of 1000 / 500 / 64). Mini 4 split-half reliability stayed at 0.99–1.00.
5. **H200 instead of H100 for 27B/32B** (H100 sold out). The extra memory let Gemma-27B run two lanes.
6. **Replay check threshold.** The first Qwen3-32B check failed on update-vs-(out − in) cosine 0.989 < 0.99. The reference is a difference of bf16 tensors and loses precision where the update is small next to the residual; the hook code is the one used in rounds 1–2. The test is now mean ≥ 0.995 and worst ≥ 0.95, which still catches a wrong hook.
7. **Raw-weight baseline generalised** to Llama (no q/k norms) and Gemma (sandwich norms, 1 + w), and run on the pods (the Mac has 16 GB of RAM).
8. **Llama-3.3-70B-Instruct on one B200** (180 GB; the bf16 weights are 141 GB) at 400 / 250 / 32 prompts, with the damping split and both MLP checks on the same pod. The damping split (`shrink_check.py`) used to load the model into CPU RAM, which does not fit at 70B next to the Jacobian sums; it now loads on the GPU and frees the weights before the analysis (tested on the tiny model first). The first B200 attempt stopped at the download because the Llama 3.3 licence (separate from 3.1) had not been accepted yet; after that, the next free B200 was picked up by a poller.

## Not run

- **OLMo-3 7B/32B** (optional third family).
- **Damping split for Gemma-27B and Qwen3-32B.** Their Jacobian sums were on the pods' disks, which were cleared when the pods stopped; recomputing costs about $5–7 per model.
- **QK check on Llama.** Why Llama's raw QK similarity rises 8B → 70B (Headline). Weights only; 70B needs a machine that can hold or stream 141 GB of weights.

## Caveats

- **Gemma's raw-space Mini 1 is high** (0.28–0.64 vs ~0.1 in Qwen/Llama), across all pair types. Concept space (the headline) removes it, which points to a shared direction that does not change the output, as Experiment A found for the Qwen shared components. Not investigated further.
- **The smallest Gemma is weak** (545 of 1000 prompts correct; Mini 2 KL values 10× the others), so it mostly marks the floor of the range.
- **Concept-space numbers depend on lens quality.** All lenses here are Neuronpedia fits on 450–850 WikiText prompts, except Llama-3.3-70B's (125 prompts); raw-space numbers do not use the lens and tell the same story.
- **The 70B's concept-space numbers are the least certain.** With the damping removed, its concept similarity is 0.069 against 0.12–0.18 in the other Qwen ≥ 4B and Llama models. That may be the thinner lens; the raw-space remainder (0.051) is in the usual range, so the conclusion does not depend on it.

## Cost

$55.32 in total (Runpod balance $189.37 → $134.05):
- Pod A (H100, $3.99/h): 01:46–04:32 UTC, 2.8 h. Gemma 270M, 1B, 4B, 12B; Qwen3-1.7B; Llama-3.1-8B-Instruct; raw-weight baselines.
- q32 and g27 (H200, $5.29/h each): 01:47–03:32 UTC, 1.75 h each.
- MLP weight follow-up (A100, $1.79/h): 05:22–05:52 UTC, $0.52.
- Llama-3.3-70B-Instruct (B200, $7.99/h): 07:13–10:23 UTC, 3.2 h, $25.36 including a 3-minute first attempt that stopped at the download. Mini 4 took 162 s per prompt; its exact-SVD analysis took another 25 minutes per run at d = 8192.

The estimate before the run was ~$55 for this set: the per-step timings it was scaled from were measured with three jobs sharing each GPU, and they overstated the real times by about half. The same applied to the 70B estimate ($60–70; actual $25). All pods are stopped (stopped-pod disk: $0.003/h).
