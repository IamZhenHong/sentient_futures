# Recurrence round 2: results

Run 4 Nov 2026 on Qwen3-4B (A100 80GB) and Qwen3-8B (H100 80GB) in parallel, with a second model family (Llama-3.1-8B) and Qwen3-14B added on 5 Nov, following `~/Downloads/Next runs design spec for the coding agent (1).md` (Experiments A0, A, B including Step 4, and C). Numbers and figures are in `results/round2/<model>/`; `results/round2/overview_round2.png` is the one-page summary and `results/round2/round2_headline.json` holds every headline number. The 29 Oct files in `results/` are unchanged.

## Headline

**The shared component is real but it is neither housekeeping nor content-specific, it is not selective to any subset of prompts, it does not grow with scale (Qwen3 4B → 8B → 14B), and all of this replicates in a second model family (Llama-3.1-8B).**

- **The regression check passed.** The current code reproduces all five 29 Oct headline numbers to within 0.0001 (tolerance ±0.01; largest single-entry difference 0.003).
- **A0: no selective subset.** Per-prompt middle-band similarity is a single bump just above its floor. The 32 relations do differ from each other, and the differences replicate on fresh prompts (split-half Spearman 0.82 on 4B, 0.90 on 8B). But the best relations reach only 7% of the floor-to-tied scale on held-out prompts, far below the spec's "a third of the way to ALBERT".
- **A: not housekeeping.** The test projects out up to 32 dominant residual coordinates or principal directions, or the mean direction, or whitens the stream. None of these changes Mini 4's shared Jacobian component: 0.244 becomes 0.243–0.261 on 4B, the same as removing random directions. This also holds for the strict per-position Jacobians, which are *more* alike across layers than the 29 Oct estimator (0.31 vs 0.23 concept on a 16-position sample). Those directions dominate the residual stream (top coordinate 43× the median on 4B, 68× on 8B, 85× on 14B) but hold only about 1.5% of the Jacobians' energy. By the spec's rule, the shared component is **distributed**.
- **B: no information-specific recurrence.** The answer direction is causally real, but weak in the middle band. In the restricted maps, blocks treat it **less** alike than a random direction. Write-vector cosine is 0.157 versus 0.205 for random on 4B; read-vector cosine is 0.107 versus 0.205. A distractor direction gives the same values as the answer. So the global negative holds at the level of the content that controls the answer.
- **B Step 4: workspace content is not processed more alike.** Workspace directions are slightly *less* shared than frequency-matched non-workspace directions. Write-vector cosine is 0.159 versus 0.168 on 4B (p < 1e-4), and 0.126 versus 0.134 on 8B.
- **Follow-up, the shared component:** in raw space it is mostly (70–80%) a uniform damping that every middle block applies. Each block's update shrinks the residual by about 25% along any direction, a content-free effect. In concept space it is not damping, and not a few readout-dominant directions either. After damping is removed, the blocks' maps agree most within the few hundred output directions the readout depends on, spread across them (Follow-up 3).
- **Follow-up, the trajectory study:** the answer's representation settles across depth, and later on harder inputs, even though there is no repeated operation. That is the recurrence *signature* without the *mechanism*. But Qwen settles by an abrupt late commit (~65–70% depth), whereas the tied ALBERT refines gradually, with oscillating steps. A genuinely recurrent decoder (Huginn-0125, one block looped) also refines gradually, without ALBERT's oscillation. It converges to a fixed point within a few iterations, later on harder prompts (Follow-up 4).
- **Second family: Llama-3.1-8B replicates every conclusion.** Its Mini 1, Mini 2, Mini 4 and Experiments A0, A and B numbers fall in Qwen's range and point the same way. Its answer direction matters earlier (the answer commits at ~50% depth, against ~69% in Qwen), but the commit is just as abrupt.
- **New, cross-model: when an answer settles is shared across models, mostly through the relation and the answer.** On the same prompts, settling depths correlate at ρ 0.48–0.54 between Llama and each Qwen model, and 0.51–0.62 among the Qwen models, beyond each model's confidence. The relation explains a third of the shared part. Within a relation, answers that are typical for the relation or frequent words settle early, and answer identity explains much of the rest. A prompt-specific part remains within Qwen (0.30–0.40) but is modest across families (about 0.2, and near zero under the logit lens). Either way, difficulty-dependent settling is robust in models with no repeated operation. The looped Huginn-0125 does not share this order (ρ ≈ 0 against the feedforward consensus): it settles fastest when the answer appears in the few-shot demonstrations.
- **C: no growth with scale, 4B → 8B → 14B.** Mini 1 sits 5%, 6% and 6% of the way from floor to tied. The Mini 4 shared component dips at 8B and returns to 4B's level at 14B (raw 0.39 / 0.32 / 0.34), with no trend. Larger models are more robust to every layer manipulation, but repeating a layer falls further behind skipping it: at k=4 repeat costs 6.6×, 9.6× and 12× as much as skip. The predicted trend runs the other way.
- **Qwen3-14B replicates everything else**, with one difference in the trajectory study: within Qwen, settling depends less on the model's own confidence as scale grows (ρ −0.27 → −0.20 → −0.09), while 14B's settling depth agrees with the other models' just as well as theirs agree with each other.

## Acceptance tests

| Test | Result |
|---|---|
| Regression: Qwen3-4B headline numbers within ±0.01 | **Pass.** Mini 1 middle concept 0.0696 / raw 0.1127 / floor 0.0172; Mini 4 layers 6–22 concept 0.2442 / raw 0.3893 (29 Oct: 0.0696 / 0.1127 / 0.0171 / 0.2442 / 0.3893) |
| ALBERT: every new same-input metric reads 1; repeat and swap cost ~0 | **Pass.** Projected Mini 1 (top-8 coordinates, mean direction, 8 random directions, whitened) min 1.000. Restricted write cos, read cos and gain-sign agreement 1.000, gain log-ratio 0. Repeat/swap KL 5e-9 |
| Random-subspace control changes similarities only slightly | **Pass.** Removing 1–32 random directions moves Mini 4 by ≤ 0.003 and Mini 1 by ≤ 0.001 |
| Causal validation: steering raises and ablation lowers log p(answer) more than a random direction, at least in the middle band | **Pass**, but effects are small (see Experiment B). Passing layers: 4B middle band 100%, 8B 92% |
| Sketch estimator agrees with exact Mini 4 | Not used. Exact Jacobians fit on the A100/H100 |
| Pipeline checks (new) | Fast analysis paths match the original code to 1e-6; JVP and VJP gains agree to 0.07% on both models |

## Experiment A0: is the Mini 1 average hiding a selective subset?

Per-prompt middle-band cosines for 1000 prompts on 4B and 903 on 8B. Each prompt has its own shuffled floor from 5 partner prompts. Values are in concept space with the 29 Oct lens (see "Lens depth" below).

| | Qwen3-4B | Qwen3-8B |
|---|---|---|
| mean (floor) | 0.070 (0.017) | 0.098 (0.045) |
| floor-to-tied | 5% | 6% |
| 90th / 95th / 99th percentile | 0.099 / 0.108 / 0.121 | 0.132 / 0.142 / 0.178 |
| prompts above the floor's 99th percentile | 66% | 33% |
| relations above floor (BH, of 32) | 31 | 30 |
| relations that differ from the rest (BH) | 12 | 16 |
| relation ranking, split-half Spearman (fresh prompts) | 0.82 | 0.90 |
| top-3 relations in one half: floor-to-tied in the other | 7% | 7% |
| single-prompt reliability (disjoint layer-pair halves) | 0.22 | 0.39 |
| correlates (Spearman): answer log p / logit-lens stable layer / answer frequency / length | −0.13 / 0.18 / −0.07 / −0.20 | 0.34 / −0.18 / −0.11 / −0.15 |

- The distribution is one bump sitting above its floor, with no separate tail. Most prompts are above the floor (66% clear its 99th percentile on 4B), so the small similarity is spread across prompts, not concentrated in a few.
- Relations really do differ, and the ranking replicates. But the spread is narrow: the top relations (4B: P740, P449, P19; 8B: P30, P178, P176) reach 6–8% of the floor-to-tied scale. On held-out prompts the top three reach 7%, against 5–6% for all prompts.
- Single-prompt differences are mostly noise in concept space (split reliability 0.22 / 0.39). The correlates are weak (|ρ| ≤ 0.34). The strongest is answer probability on 8B: confident prompts show slightly more similarity.
- **Reading:** the global negative holds across content. The held follow-ups (easy vs hard inputs) are not supported by A0.

## Experiment A: is the shared component housekeeping?

Housekeeping subspaces come from residual statistics on the Mini 1 and WikiText prompts (every position except the first), pooled over layers. Each layer is scaled by its mean squared norm, and **one subspace is shared by all layers**, so two layers are always compared on the same coordinates. The table shows the early-middle band; the random rows are the mean of 10 draws (spread < 0.001).

| Mini 4, early-middle band | 4B concept | 4B raw | 8B concept | 8B raw |
|---|---|---|---|---|
| no projection | 0.244 | 0.389 | 0.200 | 0.322 |
| top-8 / top-32 coordinates out | 0.248 / 0.261 | 0.394 / 0.397 | 0.201 / 0.210 | 0.325 / 0.327 |
| top-8 / top-32 principal directions out | 0.246 / 0.251 | 0.393 / 0.396 | 0.201 / 0.205 | 0.324 / 0.326 |
| mean direction out | 0.243 | 0.392 | 0.199 | 0.324 |
| whitened | 0.220 | 0.373 | 0.192 | 0.320 |
| 8 / 32 random directions out | 0.245 / 0.247 | 0.390 / 0.392 | 0.200 / 0.201 | 0.322 / 0.323 |
| Jacobian energy in the top-8 subspace | 1.6% | | 1.3–1.4% | |

- The residual stream is very anisotropic. On 4B the top coordinate is 43× the median magnitude and the first principal direction carries 31% of the residual energy. Yet the Jacobians barely touch these directions, so projecting them out cannot change, and does not change, the cross-layer similarity. Whitening lowers it by only 0.02.
- Mini 1 behaves the same way. Projection lowers the raw values a little, but it lowers the shuffled floor by the same amount, so the floor-to-tied position stays at 5% on 4B and 6% on 8B.
- Per-layer housekeeping subspaces overlap well with the shared one: top-8 principal directions 0.44 on 4B and 0.52 on 8B; top-8 coordinates 0.73 on 8B. So a per-layer version would not tell a different story.
- **Reading:** the shared component is distributed across the space, not carried by a few dominant channels.

## Experiment B: does the answer's direction get the same map in every layer?

Directions at depth m are v = Jᵀ diag(γ)(w_t − w̄), read with the lens of the residual entering block m. There are three kinds: the answer, a distractor, and random. The distractor is CounterFact's false target when it is a single token, otherwise another answer from the same relation. Runs used 300 prompts.

**Step 1, causal validation** (middle band, mean over layers; effects are changes in log p(answer), in nats)

| | Qwen3-4B | Qwen3-8B |
|---|---|---|
| layers passing (early / early-middle / middle / late / last) | 0 / 71 / 100 / 100 / 100 % | 0 / 59 / 92 / 100 / 100 % |
| steer α = 0.1: answer vs random | +0.027 vs +0.001 | +0.016 vs +0.001 |
| ablate: answer vs random | −0.036 vs +0.001 | −0.017 vs +0.001 |
| ablate along the answer direction at all 12 middle layers at once | −0.098 | −0.048 |
| answer-direction component at the output after a single middle-layer ablation (relative to clean) | 99% | 98% |
| share of the residual along the answer direction, \|h·v\|/\|h\| | 7.7% | 6.8% |

The answer direction is informational in the middle band by the spec's criterion, but its causal weight there is small: removing it from every middle layer costs less than 0.1 nats. Later layers rebuild it almost completely. In late layers the same ablation is decisive, costing up to −17 nats (overview figure, causal panel).

**Step 2–3, restricted maps** (same input; each pair of blocks is read on both natural inputs, as in Mini 1; middle band; tied model = 1)

| | 4B answer | 4B distractor | 4B random | 8B answer | 8B distractor | 8B random |
|---|---|---|---|---|---|---|
| write cos, c = U v | 0.157 | 0.155 | 0.205 | 0.126 | 0.127 | 0.166 |
| read cos, r = Uᵀ v | 0.107 | 0.102 | 0.205 | 0.088 | 0.083 | 0.166 |
| gain sign agreement | 0.96 | 0.98 | 1.00 | 0.94 | 0.97 | 1.00 |

- Along content directions, blocks agree **less** than along random directions. The floor-to-tied position against the random floor is negative.
- The answer and distractor directions are indistinguishable. Nothing about the direction of the *right* answer makes the maps line up.
- Gains are almost always the same sign across blocks, for every direction, so gain-sign agreement doesn't discriminate. Pushes (the update along v) are reported in the JSON. They are additive construction and are not counted as evidence of a shared map.

**Step 4, workspace vs non-workspace** (100 prompts; 10 matched pairs per prompt and depth; frequency gap 0.06–0.08 in log count)

| middle band | 4B workspace | 4B non-workspace | difference (p) | 8B workspace | 8B non-workspace | difference (p) |
|---|---|---|---|---|---|---|
| write cos | 0.159 | 0.168 | −0.010 (<1e-4) | 0.126 | 0.134 | −0.008 (<1e-4) |
| read cos | 0.110 | 0.115 | −0.006 (<1e-4) | 0.090 | 0.089 | +0.001 (0.05) |
| gain sign agreement | 0.963 | 0.991 | −0.028 (<1e-4) | 0.944 | 0.982 | −0.038 (<1e-4) |

- Both sets pass the causal check in every middle layer: steering along a token's direction raises that token's probability.
- Workspace concepts get slightly *less* shared processing than non-workspace concepts, never more.
- **Reading:** any shared processing is not tied to workspace content, so this measurement does not link the RPT and GWT indicators.

## Experiment C: scale (Qwen3-8B and Qwen3-14B)

Qwen3-14B was added on 5 Nov (one H200, see "Qwen3-14B" below for the rest of its pipeline).

| | Qwen3-4B | Qwen3-8B | Qwen3-14B |
|---|---|---|---|
| layers | 36 | 36 | 40 |
| prompts (refiltered from the 4B set) | 1000 | 903 | 901 |
| Mini 1 concept, middle (floor) | 0.070 (0.017) | 0.098 (0.045) | 0.104 (0.047) |
| Mini 1 floor-to-tied | 5% | 6% | 6% |
| Mini 1 raw, middle | 0.113 | 0.104 | 0.102 |
| Mini 2 KL repeat / skip / swap (k=2) | 0.172 / 0.098 / 0.066 | 0.099 / 0.052 / 0.029 | 0.069 / 0.036 / 0.023 |
| Mini 2 KL repeat / skip (k=4) | 1.87 / 0.28 | 1.65 / 0.17 | 1.40 / 0.12 |
| …repeat ÷ skip at k=4 | 6.6× | 9.6× | 12.0× |
| Mini 4 concept / raw, early-middle | 0.244 / 0.389 | 0.200 / 0.322 | 0.213 / 0.342 |
| Mini 4 concept / raw, middle third | 0.206 / 0.353 | 0.159 / 0.289 | 0.212 / 0.358 |

- 4B and 8B have 36 layers, so their bands are identical. 14B has 40, so its depth-fraction bands are early-middle 7–25 and middle third 13–25.
- The Mini 1 values *and* their floors rise with scale, so the floor-to-tied position stays at 5–6%.
- The Mini 4 shared component has no trend. It dips at 8B and returns to 4B's level at 14B (middle third: raw 0.353 / 0.289 / 0.358).
- Larger models are more robust to every layer manipulation: all the KLs fall. But the ordering is unchanged (repeat worse than skip, which is worse than swap), and at k=4 repeating falls *further* behind skipping as scale grows (6.6× → 9.6× → 12×).
- **Reading:** the prediction was more middle-band similarity, repeat closer to skip, and a larger shared Jacobian component. None of it is supported from 4B to 14B, and the one monotone trend (repeat vs skip) goes the other way.

## Method findings (robustness)

**Lens depth.** Mini 4's *concept-space* similarity depends on which J-lens reads the update. Values for 4B, layers 6–22:

| readout | J_{m−2} | J_{m−1} (input state) | **J_m (block output, 29 Oct)** | J_{m+1} | J_{m+2} | unembedding only | raw (no readout) |
|---|---|---|---|---|---|---|---|
| concept Frobenius cosine | 0.149 | 0.068 | **0.244** | 0.243 | 0.254 | 0.398 | 0.389 |

- An update is written into the residual at the block's output, so J_m is the matching lens and the 29 Oct choice was right. The value is stable at that depth and beyond.
- One layer earlier it collapses to 0.07. I tested one explanation: a shared subspace that every block erases, which the earlier lens would multiply away. It is **rejected**: the similarity of (I + U)U is 0.41 raw and 0.23 concept, about the same as U itself (`erase_check.json`). The dip appears to come from the lens matrices themselves.
- The raw-space number (0.39) involves no lens and is the robust reference.

**Mini 4's estimator is not the strict diagonal Jacobian.** The 29 Oct estimator (jlens's) sums the gradient over every later target position, so it includes attention's cross-position terms. On 4 prompts × 4 positions, the strict diagonal block and the estimator have per-layer cosine 0.87 (layers 6–22), and the cross-position part is about 50% of the estimator's norm. The strict block is *more* similar across layers under every readout:

| layers 6–22, same 16 positions | raw | concept, J_m | concept, J_{m−1} |
|---|---|---|---|
| strict diagonal (the spec's U) | 0.441 | 0.308 | 0.202 |
| estimator (29 Oct code) | 0.372 | 0.226 | 0.053 |

So under the spec's own definition, the 0.24 headline is if anything an underestimate of the shared component, and most of the lens-depth collapse belongs to the estimator. Experiment A's conclusion holds for the strict block too (`diag_projection_check.json`): 0.309 with no projection, 0.320 / 0.315 with the top-32 coordinates / principal directions out, 0.311 with 32 random directions out, 0.276 whitened. A full-size strict-diagonal Mini 4 would cost about 4× the estimator's compute; it is the natural upgrade if the shared component is followed up.

## Follow-up 1: most of the shared component is uniform damping, but not in concept space

Run 4 Nov evening on one H100 (`results/round2/<model>/followup/`). Mini 4 was recomputed on 32 prompts; split-half reliability is 1.00, and the band means match the 64-prompt run within 0.007. A larger strict-diagonal sample was taken on 4B (16 prompts × 8 positions, 8× the first check). The test splits each update Jacobian into its best isotropic part τ_l·I (τ_l = tr U_l / d) and the remainder (`shrink_check.py`; validated on a synthetic case, where it recovers the isotropic part exactly).

| layers 6–22 | 4B estimator | 4B strict diagonal | 8B estimator |
|---|---|---|---|
| uniform part τ_l (mean; range) | −0.27 (−0.40 to −0.19) | −0.28 (−0.44 to −0.19) | −0.23 (−0.36 to −0.14) |
| share of ‖U_l‖² it explains | 31% | 40% | 26% |
| raw cross-layer cosine: U → remainder | 0.382 → **0.116** | 0.478 → **0.142** | 0.315 → **0.091** |
| …of which the uniform parts alone account for | 0.304 | 0.395 | 0.249 |
| concept cross-layer cosine (J_m): U → remainder | 0.238 → **0.252** | 0.338 → **0.310** | 0.195 → **0.176** |

- **In raw residual space, about 70–80% of the shared component is uniform damping.** Every middle block's update shrinks the residual along an arbitrary direction by about 25%, and this is the same in every block. This is content-free. Experiment A's projections could not remove it, because a uniform shrink stays uniform after removing a few directions. It also explains why random directions showed the most cross-block agreement in Experiment B. The remaining raw similarity, 0.09–0.14, is still above the late band (~0.03).
- **In concept space, the shared component is not damping.** What the J-lens reads is as similar across layers after the uniform part is removed. So blocks share some structured map *into the readable (verbalisable) directions*. One candidate was that every block writes into the same few readout-dominant directions, a housekeeping effect in readout space rather than residual space. Follow-up 3 tested this, and it is not the case: the agreement is spread over the readout's top few hundred directions.
- **The larger strict-diagonal sample confirms the first check.** The spec's per-position Jacobians are more alike across layers than the 29 Oct estimator (raw 0.48 vs 0.38, concept 0.34 vs 0.23). Their per-layer cosine with the estimator is 0.885, and the cross-position part is 46% of the estimator's norm.

## Follow-up 2: trajectory study (the "signature" half of recurrence)

`trajectory.py`, 4 Nov evening. Correct prompts (1000 on 4B, 903 on 8B) plus prompts each model gets wrong (500 and 97). At every depth, at the answer position, the residual is read with the J-lens of that residual and with the logit lens. The figure is `results/round2/qwen3-4b/trajectory/trajectory.png`. *Settling depth* is the first layer from which the model's final answer stays top-1 under the J-lens. *Difficulty* is the tercile of the final answer probability.

| settling depth / total depth | easy | medium | hard | wrong | hard later than easy, P | ρ(settling, confidence) |
|---|---|---|---|---|---|---|
| Qwen3-4B | 0.73 | 0.74 | 0.80 | 0.95 | 0.69 | −0.27 |
| Qwen3-8B | 0.71 | 0.71 | 0.76 | 0.95 | 0.63 | −0.20 |
| ALBERT (tied, 12 passes, MLM head) | 0.73 | 0.82 | 0.88 | — | 0.83 | −0.52 |

All p < 1e-9. "P" is the probability that a random hard prompt settles later than a random easy one.

- **Both halves of the coarse signature are present.** The answer's representation settles across depth, and it settles later on harder inputs. The tied model does the same, more strongly.
- **The difficulty effect is not just circular.** Defining "hard" by the model's own final confidence is partly circular, because a low-margin answer becomes top-1 later. But independent measures agree:
  - The *other* model's confidence on the same prompt predicts settling: 8B settling vs 4B confidence ρ = −0.14, and the reverse −0.15, both p < 1e-4.
  - 4B prompts that 8B gets wrong settle later on 4B: layer 29.4 vs 27.0 of 36.

  The effect is modest, and much of it runs through the model's own confidence: within 8B-confidence terciles, 4B's confidence predicts settling only in the lowest tercile. Answer-word frequency barely matters (ρ = −0.10 on 4B, not significant on 8B).
- **The shape differs from the tied model's.**
  - Qwen does not refine gradually. Its distance from the final prediction stays flat (~10 nats under the J-lens) from 20% to 60% depth, then drops sharply. The answer goes from almost never top-1 to ~70% top-1 within a few layers around 65–70% depth. On hard prompts it partly un-settles again around 80% depth.
  - ALBERT's readout approaches its answer smoothly. KL shrinks at 81% of steps, against 62–66% for Qwen.
  - ALBERT's consecutive updates alternate direction (turning cosine mostly −0.3 to −0.5). Qwen's late updates point the same way (+0.1 to +0.4).
  - This matches Experiment B: the answer direction carries almost no causal weight until ~65% depth, then becomes decisive.
- **Reading:** this is the dissociation the project plan named as its best outcome, with one qualification. The coarse recurrence signature (settling, later on harder inputs) appears in a model that has no repeated operation, so the signature alone cannot diagnose recurrence. The finer shape does separate them: an abrupt late commit with same-direction steps in Qwen, against gradual, oscillating refinement in the tied model. Any trajectory-based indicator would need that shape, not just settling.

## Second model family: Llama-3.1-8B

Run 5 Nov on one H100 80GB (03:09–04:04 UTC): the full round-2 pipeline plus the shrinkage test and the trajectory study. Llama-3.1-8B has 32 layers (pre-norm, untied embeddings); its lens is Neuronpedia's `llama3.1-8b` J-lens. The prompts are the 1000-prompt pool with every answer re-tokenized by Llama's tokenizer; all answers stayed single-token and Llama answers 936 correctly. Bands are depth fractions, so for 32 layers early-middle is 5–20 and the middle third 10–20. Mini 4 split-half reliability is 1.00.

| | Qwen3-4B | Qwen3-8B | Llama-3.1-8B |
|---|---|---|---|
| Mini 1 concept, middle (floor); floor-to-tied | 0.070 (0.017); 5% | 0.098 (0.045); 6% | 0.116 (0.064); 6% |
| Mini 2 KL repeat / skip / swap (k=2) | 0.172 / 0.098 / 0.066 | 0.099 / 0.052 / 0.029 | 0.172 / 0.077 / 0.054 |
| Mini 2 KL repeat / skip (k=4) | 1.87 / 0.28 | 1.65 / 0.17 | 2.31 / 0.24 |
| Mini 4 concept / raw, early-middle | 0.244 / 0.389 | 0.200 / 0.322 | 0.254 / 0.349 |
| A0: top-3 relations, held-out floor-to-tied | 7% | 7% | 8% |
| A: Mini 4 concept, top-8 / top-32 principal directions out | 0.246 / 0.251 | 0.201 / 0.205 | 0.259 / 0.260 |
| A: Jacobian energy in the top-8 principal subspace | 1.6% | 1.3% | 1.6% |
| B: ablate the answer direction at every middle layer | −0.10 nats | −0.05 | **−0.77** |
| B: answer share of the residual, \|h·v\|/\|h\| | 7.7% | 6.8% | **16.7%** |
| B: write cos, answer / distractor / random | 0.157 / 0.155 / 0.205 | 0.126 / 0.127 / 0.166 | 0.136 / 0.143 / 0.227 |
| B: read cos, answer / distractor / random | 0.107 / 0.102 / 0.205 | 0.088 / 0.083 / 0.166 | 0.136 / 0.128 / 0.227 |
| B Step 4: write cos, workspace vs non-workspace | 0.159 vs 0.168 | 0.126 vs 0.134 | 0.142 vs 0.160 |
| Shrinkage: τ (mean), raw U → remainder | −0.27, 0.382 → 0.116 | −0.23, 0.315 → 0.091 | −0.26, 0.349 → 0.070 |
| Shrinkage: concept U → remainder | 0.238 → 0.252 | 0.195 → 0.176 | **0.254 → 0.163** |
| Trajectory: settling depth, easy / medium / hard / wrong | 0.73 / 0.74 / 0.80 / 0.95 | 0.71 / 0.71 / 0.76 / 0.95 | **0.54 / 0.56 / 0.67 / 0.94** |
| Trajectory: P(hard settles later), ρ(settling, confidence) | 0.69, −0.27 | 0.63, −0.20 | 0.71, −0.35 |

(4B and 8B shrinkage numbers are from the 32-prompt follow-up run; Llama's from its 64-prompt Mini 4. All comparisons have p < 1e-4 unless stated.)

- **Every round-2 conclusion replicates in a second family.**
  - Mini 1 sits 6% of the way from floor to tied.
  - Repeating a layer costs much more than skipping it (k=4: 2.31 vs 0.24 nats).
  - Mini 4's shared component is the same size as Qwen's.
  - Projecting out housekeeping directions doesn't change it. Llama's residual stream is less anisotropic than Qwen's (top coordinate 19× the median, against 43×), but the Jacobians again put only 1.6% of their energy there.
  - The best relations reach 8% of the floor-to-tied scale on held-out prompts.
  - Blocks agree *less* along the answer direction than along a random one; the answer and distractor directions are indistinguishable; and workspace directions are less shared than non-workspace ones (p < 1e-4).
- **Llama's answer direction matters earlier and more.** Its causal check passes in every early-middle layer (Qwen 59–71%). Ablating the answer direction at every middle layer costs 0.77 nats, against 0.05–0.10 in Qwen, and the direction holds 17% of the residual rather than 7–8%. Even so, the restricted maps are no more alike along it.
- **Shrinkage: the same uniform damping, with one difference.** Llama's middle blocks also shrink the residual by about a quarter in every direction (τ ≈ −0.26), and this accounts for 0.30 of the 0.35 raw similarity. Unlike Qwen, removing it also lowers the *concept-space* similarity, from 0.254 to 0.163. So in Llama about a third of the concept-space sharing is the same damping seen through the lens. The structured remainder is still there, at a level similar to Qwen3-8B's.
- **Trajectory: earlier, equally abrupt.**
  - Llama's answer goes from top-1 on 10% of correct prompts to 60% between 47% and 53% of depth; in Qwen this happens between 67% and 69%.
  - Consecutive updates point in alternating directions before the commit and the same direction after it (turning cosine −0.18 before, +0.08 after; Qwen −0.11 / +0.20 and −0.07 / +0.24). ALBERT alternates throughout (−0.4).
  - After committing, Llama's readout drifts away from its final prediction again (median KL rises by 1.4 nats between ~60% and ~85% depth) and returns only in the last few layers. Qwen's barely does (0.04–0.14 nats).
- **New: settling depth is shared across families.** On the same prompts, Llama's settling depth correlates with each Qwen model's at ρ ≈ 0.5, beyond what either model's confidence explains (see "Settling depth is shared across models" below).
- **Reading:**
  - The negative result about the mechanism holds across two independently trained families: no repeated operation, and no shared processing of content.
  - The signature is now stronger. How late an answer becomes readable is shared by two families beyond what either model's confidence explains, mostly through the relation and the answer (see "What the shared settling depth is made of").
  - So difficulty-dependent settling is a robust feature of feedforward transformers in both families. That makes it even less diagnostic of recurrence on its own. The abrupt-commit shape still separates both families from the tied model.

## Qwen3-14B: the rest of the pipeline

Run 5 Nov on one H200 141GB (03:12–05:05 UTC): the full round-2 pipeline plus the shrinkage test and the trajectory study, on the same three-lane schedule as 8B. The lens is Neuronpedia's `qwen3-14b` J-lens. 14B answers 901 of the 1000 pool prompts correctly. Mini 4 split-half reliability is 1.00. Scale comparisons for Mini 1, 2 and 4 are in Experiment C above.

| | Qwen3-4B | Qwen3-8B | Qwen3-14B |
|---|---|---|---|
| A0: relations above floor / differing from the rest (BH, of 32) | 31 / 12 | 30 / 16 | 31 / 13 |
| A0: relation split-half ρ; top-3 held-out floor-to-tied | 0.82; 7% | 0.90; 7% | 0.79; 8% |
| A: top residual coordinate, × median | 43× | 68× | 85× |
| A: Mini 4 concept, none / top-32 principal out / 32 random out | 0.244 / 0.251 / 0.247 | 0.200 / 0.205 / 0.201 | 0.213 / 0.220 / 0.214 |
| A: Jacobian energy in the top-8 principal subspace | 1.6% | 1.3% | 1.4% |
| B: causal pass, early-middle / middle layers | 71% / 100% | 59% / 92% | 53% / 69% |
| B: ablate the answer direction at every middle layer | −0.10 nats | −0.05 | −0.05 |
| B: answer share of the residual, \|h·v\|/\|h\| | 7.7% | 6.8% | 6.7% |
| B: write cos, answer / distractor / random | 0.157 / 0.155 / 0.205 | 0.126 / 0.127 / 0.166 | 0.144 / 0.144 / 0.173 |
| B: read cos, answer / distractor / random | 0.107 / 0.102 / 0.205 | 0.088 / 0.083 / 0.166 | 0.096 / 0.095 / 0.173 |
| B Step 4: write cos, workspace vs non-workspace | 0.159 vs 0.168 | 0.126 vs 0.134 | 0.147 vs 0.156 |
| Shrinkage: τ (mean), raw U → remainder | −0.27, 0.382 → 0.116 | −0.23, 0.315 → 0.091 | −0.21, 0.341 → 0.092 |
| Shrinkage: concept U → remainder | 0.238 → 0.252 | 0.195 → 0.176 | 0.213 → 0.168 |
| Trajectory: settling depth, easy / medium / hard / wrong | 0.73 / 0.74 / 0.80 / 0.95 | 0.71 / 0.71 / 0.76 / 0.95 | 0.71 / 0.72 / 0.75 / 0.96 |
| Trajectory: P(hard settles later), ρ(settling, confidence) | 0.69, −0.27 | 0.63, −0.20 | **0.56, −0.09** |
| Trajectory: ρ(settling, confidence) under the logit lens | −0.41 | −0.32 | −0.27 |
| Trajectory: answer top-1 rises from 10% to 60% of prompts, depth | 0.67 → 0.69 | 0.67 → 0.69 | 0.65 → 0.72 |

(4B and 8B shrinkage numbers are from the 32-prompt follow-up run; 14B's from its 64-prompt Mini 4. All comparisons have p < 1e-4 unless stated.)

- **Every round-2 conclusion holds at 14B.**
  - Relations differ and the ranking replicates, but the top three reach only 8% of the floor-to-tied scale on held-out prompts.
  - 14B's residual stream is the most anisotropic of the four models (top coordinate 85× the median), yet the Jacobians put only 1.4% of their energy in the dominant directions. Projecting them out moves Mini 4 no more than random projections do.
  - Blocks agree *less* along the answer direction than along a random one. The answer and distractor directions are indistinguishable. Workspace directions are less shared than non-workspace ones (p < 1e-4).
- **The causal check passes in fewer middle layers** (69%, against 92–100% for 4B and 8B), and the answer direction carries the same small weight there (−0.05 nats when ablated at every middle layer). Late ablation is decisive, as before: −17 nats at the last layer. The one last-band layer that fails (layer 39) fails only on the steering half.
- **Shrinkage: the same uniform damping.** τ ≈ −0.21 explains 29% of ‖U‖² and 0.28 of the 0.34 raw similarity. In concept space, removing it lowers the similarity a little (0.213 → 0.168). That is like 8B: between 4B, where it doesn't drop, and Llama, where it drops by a third.
- **Trajectory: the same abrupt late commit, but less tied to the model's own confidence.**
  - The answer still commits late (65–72% depth, over three layers rather than one), consecutive updates still turn from alternating to aligned at the commit (turning cosine −0.04 before, +0.22 after), and wrong prompts settle at the very end (0.96).
  - But within Qwen, settling depends less on the model's own confidence as scale grows. P(hard settles later) falls from 0.69 to 0.63 to 0.56 (14B: p = 0.01), and ρ from −0.27 to −0.20 to −0.09 (p = 0.006). The logit lens shows the same weakening, from a higher level (−0.41 → −0.27).
  - The part shared with other models does not weaken (next section). 14B's settling depth agrees with 4B's at ρ 0.56, about as well as 4B and 8B agree with each other (0.62). So at 14B, settling depth tracks the relation, the answer and the prompt more than the model's own confidence.

## Settling depth is shared across models

`trajectory_cross_model.py`, `results/round2/trajectory_cross_model.json`. Each pair uses only the prompts both models answer correctly. Confidence is the final answer log-probability. All correlations are rank (Spearman) correlations.

| A × B | prompts | A's settling vs B's confidence / B's vs A's | settling, A vs B | …within relation | …within relation, controlling both confidences and prompt and answer length |
|---|---|---|---|---|---|
| Llama × Qwen3-4B | 934 | −0.18 / −0.17 | 0.48 | 0.38 | 0.36 |
| Llama × Qwen3-8B | 872 | −0.20 / −0.19 | 0.50 | 0.42 | 0.40 |
| Llama × Qwen3-14B | 869 | −0.16 / −0.19 | 0.54 | 0.46 | 0.44 |
| Qwen3-4B × Qwen3-8B | 900 | −0.15 / −0.14 | 0.62 | 0.54 | 0.54 |
| Qwen3-4B × Qwen3-14B | 899 | −0.09 / −0.09 | 0.56 | 0.47 | 0.46 |
| Qwen3-8B × Qwen3-14B | 848 | −0.06 / −0.04 | 0.51 | 0.47 | 0.46 |

Prompts that one model gets wrong settle later in the other (mean settling layer, other-wrong vs both-right; P is the probability that a random other-wrong prompt settles later than a random both-right one). Pairs with fewer than 10 such prompts are omitted; the pool was built from prompts 4B answers correctly.
- Llama on prompts Qwen3-8B gets wrong: 21.7 vs 18.7 of 32 (P = 0.65, p = 1e-5). On prompts Qwen3-14B gets wrong: 21.9 vs 18.7 (P = 0.67, p = 2e-6).
- Qwen3-4B on prompts Llama gets wrong: 28.9 vs 27.2 of 36 (P = 0.62, p = 8e-4). On prompts Qwen3-14B gets wrong: 29.0 vs 27.1 (P = 0.64, p = 4e-6).
- Qwen3-4B on prompts Qwen3-8B gets wrong: 29.4 vs 27.0 of 36 (P = 0.65, p = 2e-7). Qwen3-8B on prompts Qwen3-14B gets wrong: 28.8 vs 26.0 of 36 (P = 0.69, p = 4e-7). Qwen3-14B on prompts Qwen3-8B gets wrong: 31.1 vs 28.9 of 40 (P = 0.64, p = 4e-4).
- Weaker in the two pairs where Llama is the model that gets it wrong: Qwen3-8B 27.0 vs 26.1 (P = 0.54, p = 0.2), Qwen3-14B 30.3 vs 29.0 (P = 0.58, p = 0.06).

### What the shared settling depth is made of

`settling_features.py`, `results/round2/settling_features[_logit].json`. Used: the 826 prompts all four models answer correctly. Each model's settling depth is taken as a rank and residualised on its own confidence. The *consensus* is the mean over the four models (higher = later). Its reliability is 0.82, from splitting the models into halves (Spearman–Brown), so it is a stable property of the prompt.

- **The relation explains 33% of the consensus.** Prompt features add little on top of it: 44% for relation plus 13 features, against a ceiling of 82%.
- **Within a relation, what matters is the answer, not the subject or the prompt.** Spearman ρ with the consensus, within relation (negative = earlier):

  | | J-lens | logit lens |
  |---|---|---|
  | how typical the answer is in its relation (share of the relation's prompts with the same answer) | **−0.30** | −0.27 |
  | answer frequency (WikiText, Qwen tokenizer) | −0.15 | **−0.33** |
  | answer length in characters | −0.21 | −0.14 |
  | answer already in the few-shot demonstrations (43% of prompts) | −0.13 | −0.10 |
  | subject length, digits or overlap with the demonstrations; subject-to-answer distance; prompt length; source | \|ρ\| ≤ 0.07 | \|ρ\| ≤ 0.12 |

- **The answer token itself carries much of it.** Take the 574 prompts whose answer occurs at least 3 times within the relation (85 answers). Adding answer identity raises the variance explained from 46% (relation only) to 73%.
- **How much cross-model agreement is left after removing the answer.** Within relation, each model's settling residualised on its own confidence:

  | | J-lens: all prompts | + features | repeated-answer prompts | …within answer | logit lens: all | …within answer |
  |---|---|---|---|---|---|---|
  | Qwen3-4B × 8B | 0.57 | 0.54 | 0.53 | **0.40** | 0.51 | 0.30 |
  | Qwen3-4B × 14B | 0.49 | 0.45 | 0.49 | **0.38** | 0.39 | 0.26 |
  | Qwen3-8B × 14B | 0.46 | 0.43 | 0.42 | **0.30** | 0.40 | 0.28 |
  | Llama × Qwen3-4B | 0.38 | 0.34 | 0.34 | **0.19** | 0.18 | 0.08 |
  | Llama × Qwen3-8B | 0.39 | 0.37 | 0.37 | **0.22** | 0.13 | −0.02 |
  | Llama × Qwen3-14B | 0.45 | 0.38 | 0.38 | **0.20** | 0.23 | 0.13 |

  The logit-lens versions of the cross-model analysis are in `trajectory_cross_model_logit.json`. With all controls, cross-family agreement there is 0.13–0.22, against 0.40–0.48 within Qwen.

**Reading:**
- How late an answer becomes readable is shared across models mostly because it depends on **the relation and the answer**. Answers that are typical for their relation, or frequent words, become top-1 early in every model. A plausible reading is that they are the model's default guess for the relation before the subject-specific fact is retrieved, but these runs did not record which token is top-1 before settling, so that is not checked. Answers the model could copy from the demonstrations settle slightly earlier.
- Beyond the answer, a **prompt-specific** part remains:
  - Within Qwen it is clearly present (0.30–0.40 within answer, and 0.26–0.30 under the logit lens).
  - Across families it is modest (about 0.2) under the J-lens and close to zero under the logit lens.
  - So the earlier statement, that settling depth is a model-independent property of the prompt, overstated it. Settling depth is a property of the relation and answer, shared across families. The individual prompt's contribution is shared mainly within a family.
- This does not change the trajectory study's conclusion. Difficulty-dependent settling appears in models with no repeated operation, so it cannot by itself diagnose recurrence.
- The shared order belongs to the feedforward stacks: the looped decoder Huginn-0125 orders the same prompts differently (Follow-up 4).

## Follow-up 3: the concept-space shared component is spread over the readout's subspace

`readout_check.py`, run 5 Nov on one H100 (`results/round2/<model>/readout_check/`). Mini 4 was recomputed on 32 prompts per model; band means are within 0.01 of the 64-prompt runs.

Follow-up 1 left one candidate for the concept-space part of the shared component: every block writes into the same few directions that dominate the readout. To test it, the script takes each layer's readout metric M_m = P_mᵀP_m (P_m is that layer's J-lens) and finds its top output directions. It then recomputes the cross-layer similarity of the update remainder R with those directions removed. R is U minus its uniform damping. As a control, the same number of random directions is removed.

Early-middle band:

| | Qwen3-4B | Qwen3-8B | Qwen3-14B | Llama-3.1-8B |
|---|---|---|---|---|
| readout weight in its top 8 / top 256 directions | 38% / 89% | 44% / 86% | 46% / 83% | 34% / 74% |
| overlap of the top-8 readout directions across layers (chance) | 0.39 (0.003) | 0.37 (0.002) | 0.35 (0.002) | 0.37 (0.002) |
| remainder's raw energy in the top 8 / top 256 directions, × chance | 1.25× / 0.94× | 1.33× / 0.97× | 1.34× / 0.99× | 1.13× / 0.86× |
| remainder similarity, concept (raw) | 0.252 (0.116) | 0.176 (0.091) | 0.166 (0.090) | 0.160 (0.069) |
| …top 8 readout directions removed (8 random removed) | **0.292** (0.251) | **0.217** (0.176) | **0.224** (0.166) | **0.184** (0.159) |
| …top 32 removed (32 random) | 0.277 (0.250) | 0.209 (0.175) | 0.216 (0.166) | 0.161 (0.159) |
| …top 256 removed (256 random) | **0.134** (0.239) | **0.119** (0.171) | **0.119** (0.163) | **0.075** (0.154) |
| …only the top 8 kept | 0.207 | 0.144 | 0.125 | 0.175 |
| …only the top 64 kept, equally weighted | **0.322** | **0.242** | **0.252** | **0.234** |

Readout weight is the share of tr M_m. Chance overlap and chance energy are k/d.

- **It is not a few readout directions.**
  - The readout's dominant directions are the same across depth: overlap about 0.37, against a chance level of 0.003 or less.
  - But blocks write no more energy into them than chance would give.
  - Removing the top 8–32 directions *raises* the similarity rather than lowering it. Removing random directions changes it by at most 0.013.
  - The very top directions are less shared than the rest. In the three Qwen models, keeping only the top 8 gives a lower similarity than the full readout.
- **It is spread over the readout's subspace.**
  - Similarity falls to the raw level only when the top 128–256 directions are removed, which is 74–89% of the readout's weight.
  - Restricted to the top 64 directions with equal weight, the remainders are more alike than under the lens itself: 0.23–0.32. That is 2.7–3.4× their similarity over the whole residual stream (raw).
  - By symmetry, a random subspace of the same size would read about the raw value. This was not computed.
- **The middle band shows the same pattern.** On 4B: 0.190 with the full readout, 0.131 with the top 256 removed, 0.252 on the equal-weight top 64, and 0.129 raw. The late band stays low in every variant (≤ 0.08), so the contrast between the middle and late bands does not come from the weighting.
- **The full update U moves the other way, towards its raw value.** On 4B it goes from 0.238 to 0.316 with the top 256 removed. Outside the readout subspace, the uniform damping dominates. This is consistent with Follow-up 1.
- **Reading:**
  - The concept-space shared component is not housekeeping in readout space.
  - After removing their uniform damping, the middle blocks' maps agree more in the few hundred output directions the readout depends on than anywhere else. The agreement is spread across those directions rather than concentrated in the top few.
  - One content-free explanation remains: an extra damping (or gain) of the output-relevant subspace, the same in every block, on top of the uniform one. It would show up as a shared mean of R within that subspace, tr(Q_kᵀ R_l Q_k)/k. That quantity was not recorded and the Jacobians were not kept (see "Not run").

## Follow-up 4: a looped decoder (Huginn-0125) refines gradually, and orders prompts differently

`looped_trajectory.py` and `trajectory_shapes.py` (figure: `results/round2/trajectory_shapes.png`), run 5 Nov on the same pod in 12 minutes. Outputs: `results/round2/huginn-0125/`, `trajectory_shapes.json`, and the cross-model files from `huginn_settling.py` and `trajectory_cross_model.py`.

**The model.** Huginn-0125 (Geiping et al. 2025) is a 3.5B autoregressive decoder. Its middle is one 4-layer block applied repeatedly to a latent state that starts as random noise. It was trained with a random number of iterations, so its own output head can read the state after any iteration. That makes it the recurrent counterpart that ALBERT (an encoder with a masked-LM head) was not.

**The setup.**
- Each prompt ran for 64 iterations (the model's default is 32), reading the answer position after each iteration.
- The prompts are those from the pool and the wrong set whose answer is a single Huginn token: 826 and 430.
- Huginn answers 81% of those pool prompts correctly: 778 correct prompts in total and 478 wrong.
- The *settling step* is the first iteration from which the final answer stays top-1.

Correct prompts:

| | Qwen3-4B / 8B / 14B | Llama-3.1-8B | ALBERT (tied) | Huginn-0125 (looped) |
|---|---|---|---|---|
| readout | J-lens | J-lens | own head | own exit |
| median settling step (of) | 27/36, 25/36, 29/40 | 17/32 | 10/12 | 3/64 |
| answer top-1 on 10% → 60% of prompts, at step | 24→25, 24→25, 26→29 | 15→17 | 5→10 | 1→4 |
| KL to the final prediction shrinks, share of steps before settling | 0.63 / 0.62 / 0.63 | 0.60 | 0.79 | **0.89** |
| turning cosine of consecutive updates, before / after settling | 0.00 / +0.14, +0.04 / +0.18, +0.06 / +0.22 | −0.10 / +0.09 | −0.40 / −0.19 | −0.13 / −0.30 |
| relative step size over the last 10% of steps | 0.43 / 0.40 / 0.40 | 0.48 | 0.94 | **0.014** |
| P(hard settles later); ρ(settling, confidence) | 0.69 / 0.63 / 0.56; −0.27 / −0.20 / −0.09 | 0.71; −0.35 | 0.83; −0.52 | 0.76; −0.39 |

- **The coarse signature is present, as expected for a recurrent model.**
  - Harder prompts take more iterations: mean 2.8 / 4.5 / 7.4 for easy / medium / hard (P = 0.76, p = 2e-25).
  - Prompts it gets wrong take longer still: 10.9 (P = 0.72).
  - The random initial state does not matter. On 200 prompts re-run with another seed, the final answer was the same on every one, and settling steps correlate at ρ 0.88 (mean difference 0.7 iterations).
- **The approach is gradual, not an abrupt late commit.**
  - There is no flat phase. One iteration takes the median KL from 9.5 to 2.5 nats and already puts the answer at top-1 on 24% of prompts.
  - From there the distance roughly halves every iteration (1.6, 0.74, 0.38 and 0.22 nats at iterations 2–5).
  - KL shrinks on 89% of steps before settling. That is more than ALBERT (79%) and far more than the feedforward models (60–63%), whose distance stays flat until ~65% depth (~50% in Llama) and then drops.
  - From iteration 20 on, the answer is top-1 on at least 99.2% of correct prompts. Once converged, the latent moves only 1.4% per iteration.
- **It does not oscillate the way ALBERT does.**
  - Only the first updates partly reverse each other (turning cosine −0.36, then −0.12). During the approach (iterations 3–16), consecutive updates are uncorrelated (+0.03).
  - Once converged the turning cosine is −0.46. That is what small independent jitter around a fixed point gives (−0.5), here with steps of 1.4%.
  - ALBERT alternates (−0.4) while still moving 64–94% of its state per pass.
  - So the oscillation was a property of ALBERT, not of recurrence.
- **Huginn orders the prompts differently from the feedforward models.** This uses the 600 prompts all five models answer correctly.
  - The models broadly agree on which prompts are easy: Huginn's confidence correlates with each other model's at ρ 0.43–0.55.
  - Prompts one model gets wrong settle later in the other. For example, Qwen3-4B on prompts Huginn gets wrong: layer 28.4 vs 26.7 of 36 (P = 0.60, p = 4e-5). Huginn on prompts 4B gets wrong: 7.5 vs 4.5 iterations (p = 6e-4).
  - But the settling order does not agree. Against each feedforward model, ρ is −0.11 to +0.04 raw, and +0.07 to +0.16 within relation with all controls. Among the feedforward models it is 0.36–0.54 with the same controls.
  - Against the four-model consensus (residualised on confidence), ρ is −0.02 raw and +0.13 within relation. At the level of relation means it is reversed: ρ −0.47 over 29 relations.
  - The logit lens gives the same picture: −0.11 raw and +0.10 within relation.
- **Huginn's settling follows the demonstrations.**
  - Within relation, an answer that already appears in the few-shot demonstrations shortens Huginn's settling much more than the feedforward models' (ρ −0.39 vs −0.14). Frequent answers also settle earlier (−0.31 vs −0.12).
  - Some relations' answers usually appear in the demonstrations: religion, position held, profession. For example, in the religion relation the answer is in the demonstrations on 97% of prompts. These relations settle earliest in Huginn, and latest in the feedforward consensus relative to confidence. The relation-level ρ with the share of prompts whose answer is in the demonstrations is −0.58 for Huginn and +0.44 for the consensus.
  - Longer answers settle later in Huginn (+0.21) but earlier in the consensus (−0.22).
- **Reading:**
  - With a recurrent *decoder*, the trajectory shape separates the architectures more cleanly than ALBERT did.
    - The looped model converges on its answer gradually and monotonically from the first iteration, to a fixed point where its state stops moving.
    - The feedforward stacks keep the answer unreadable for most of their depth, then commit within a few layers.
  - ALBERT's alternating steps do not recur in Huginn, so they are not a marker of recurrence. The candidate markers are a monotone approach with no flat phase, and convergence to a fixed point.
  - The settling order the feedforward models share (previous sections) is a property of feedforward stacks retrieving a fact. It is not a model-independent difficulty of the prompt: a recurrent model orders the same prompts mainly by how easily the answer can be taken from the context.
- **Caveats:**
  - This is one looped model.
  - It was trained with a random number of iterations, which itself rewards reaching a usable answer early. A weight-tied model trained at a fixed depth might behave differently.
  - Its readout is its own trained exit. The feedforward models are read with a lens fitted afterwards, although the logit lens gives the same comparison.

## Not run

- Nothing in the spec remains unrun.
- One follow-up is proposed but not run: whether every middle block applies the same extra damping (or gain) to the readout's top output directions. The test is the mean of the update remainder within that subspace, tr(Q_kᵀ R_l Q_k)/k, per layer (Follow-up 3). It needs the Mini 4 Jacobians again, about 1 GPU-hour for the four models, since they were not kept.

## Changes from the spec, and why

1. **Parallel instead of A0 → A → B → C.** The user asked to run in parallel. C computed every housekeeping k and the whitened variant, so A's choice of k became an analysis-time choice. The regression check still gated the report.
2. **One shared housekeeping subspace for all layers**, rather than one per layer. Removing different directions from different layers would by itself lower their similarity. Per-layer subspaces were computed and overlap the shared one at 0.44–0.73.
3. **Whitening:** S⁻¹US uses the pooled per-coordinate standard deviation, and the concept readout keeps residual coordinates on the output side (P_m U S). Mini 1 whitening is raw only, since an update vector has no input side.
4. **Mini 4's U is the jlens estimator, not the strict diagonal block.** The spec says the existing code computes the diagonal block; it doesn't. The estimator was kept for the regression check and the strict block was checked separately (above). Experiment B's maps are strictly diagonal, because the answer is the last token.
5. **Lens convention, including a mistake I made and corrected.** I first believed the 29 Oct readout used the lens one layer too deep, and ran Experiment A's first pass with the input-state lens J_{m−1}. That was wrong for updates. A was recomputed with J_m, and the input-lens version is kept in `expA_inputlens/` for reference. Experiment B's directions *do* use the input-state lens, because they perturb the residual entering the block. B's concept-space write cosine (`c_concept` in the JSON) used the input-state lens and is dominated by the readout's anisotropy (answer ≈ distractor ≈ 0.8), so it is not used.
6. **Workspace definition.** jlens exposes no workspace measure, so I used the spec's fallback: top-10 word-like tokens by J-lens readout (jlens's own display mask), answer excluded. The non-workspace set is readout ranks 500–1000, frequency-matched one-to-one on WikiText-103 counts. Step 4 used 100 prompts and its causal check 50, to keep it within the pod session.
7. **Causal pass rule:** at α = 0.1, steering raises and ablation lowers log p(answer) relative to the random direction (paired 95% CI excludes 0), and by at least 2× the random effect.
8. **A0 replication for single prompts** uses two disjoint measurements of the same prompt: layer pairs with l + l′ even vs odd, and earlier-input vs later-input readings. There is no second copy of a prompt to split.
9. **No network volume.** The pods were deployed without one, so the cached arrays (Mini 1 updates, Mini 4 Jacobians) were lost when the pods stopped. All results were pulled (8B checksum-verified) first. Rerunning the expensive parts costs about 1 GPU-hour per model.
10. **Qwen3-14B (optional in the spec) was run on 5 Nov**, after 4B and 8B, with the same code and schedule, on an H200 141GB. That host uses cgroup v1, so the per-process thread cap was extended to read the v1 CPU quota (20 CPUs, 6 threads per process). Its cached arrays were again not kept beyond the pull.
11. **Follow-ups 3 and 4 (5 Nov)** recomputed the Mini 4 Jacobians on 32 prompts per model, because the caches had gone with the earlier pods. Huginn-0125's model code (loaded with `trust_remote_code`) fails under the pod's transformers 5, so that step alone used a side install of transformers 4.56.2. Only prompts whose answer is a single Huginn token were used.

## Caveats

- One task (factual recall), the answer position only, and four models from two families (Qwen3 4B/8B/14B, Llama-3.1-8B). The looped Huginn-0125 was used for the trajectory study only. The prompt pool was built from prompts Qwen3-4B answers correctly.
- The concept-space numbers depend on the readout depth (above). Raw space agrees with every qualitative conclusion.
- The restricted maps are linearisations at one position and one input. A shared nonlinear operation that looks different to first order would not be caught.
- ALBERT is still a cross-architecture tied control (post-LN masked LM), not a matched toggle.

## Cost

Follow-ups 3 and 4 (5 Nov): one H100 80GB HBM3 at $3.99/h from 05:25 to 06:45 UTC, about 1.3 GPU-hours (~$5.30). The run itself took 05:40–06:44. Huginn's smoke test first failed under transformers 5 and was fixed with the side install (Changes, item 11) before the run started. Created by Claude through the Runpod API, and stopped automatically after a checksum-verified pull of all 25 files.

Qwen3-14B (5 Nov): one H200 141GB at $5.29/h from 02:35 to 05:06 UTC, about 2.5 GPU-hours (~$13). The run itself took 03:12–05:05. Before that the pod took about 15 minutes to get an SSH port, then the model download and smoke test, which ran twice because a stale launcher of mine started a second one concurrently (the second was discarded; the run used the clean pass). Created by Claude through the Runpod API and stopped automatically after a checksum-verified pull of all 71 files.

Llama-3.1-8B (5 Nov): one H100 80GB HBM3 from 02:58 to 04:05 UTC, about 1.1 GPU-hours (~$4.50). Created by Claude through the Runpod API; the Hugging Face token reached the pod only as the user's Runpod secret. Stopped automatically after a checksum-verified pull of all 71 files.

Follow-ups (4 Nov evening): one H100 80GB (US-NE-1) from 15:14 to 16:20 UTC, about 1.1 GPU-hours (~$3). It was stopped automatically after a checksum-verified pull of all 35 files.

Two pods ran in parallel from about 12:00 UTC: an A100-SXM4 80GB (US-MD-1) until 14:30, and an H100 80GB HBM3 (AP-IN-1) until 14:15. Both were stopped from inside once their results were pulled. That is about 2.5 + 2.2 GPU-hours, roughly $10–12 at console rates; check the Runpod billing page for the exact figure. About 25 minutes of that was lost to one restart: the containers' CPU quota (13 and 23 CPUs) was far below the host core count the processes saw, so they oversubscribed threads, and an imperfect first restart left duplicate processes running. A per-process thread cap fixed it, and all reported runs are from the clean restart.
