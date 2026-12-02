# Recurrence minis: results

Run 29 Oct 2026 on Qwen3-4B (36 layers) with the Neuronpedia J-lens, plus ALBERT-xxlarge-v2 as the tied control. All four minis and the raw-weight baseline ran. Figures and numbers are in `results/`; `results/overview.png` is the one-page summary.

## Headline

**Qwen3-4B's middle layers do not behave like a repeated operation.** In the plan's terms the result is mostly *specialist layers*, with an *interchangeable-but-idle* component:

- **No bright block (Mini 1).** Fed the same state, two middle blocks make updates with concept-space cosine 0.07. The random floor is 0.02 and the tied model is 1. On the plan's floor-to-tied scale, that puts Qwen **5% of the way** to the tied model.
- **Repeat loses to skip (Mini 2).** Putting block A in place of its neighbour B is *worse* than removing B: middle-band KL 0.17 vs 0.10. With 4 layers it's much worse: KL 1.87 vs 0.28, accuracy 50% vs 87%. Repeat is even worse than a random push of the same size (KL 0.08). Repeat beats skip in only 24% of middle (layer, prompt) cases at k=2, and 8% at k=4.
- **But middle layers are swappable and individually dispensable.** Swapping two adjacent middle blocks costs KL 0.07 and keeps 95% accuracy, while swapping at either edge destroys the output (KL ~11). Skipping one middle block costs KL 0.10.

So the middle band commutes and tolerates the loss of any one layer, but its layers are not doing each other's jobs. By the plan's own rule, the trajectory study would then be measuring feedforward construction, not recurrence.

## Mini 1: same input, same update?

Each block was run on the residual entering every block, on 1000 factual prompts at the answer position. The cosine between two blocks' updates is averaged over pairs within a band. The headline numbers pair each (l, l′) on both blocks' natural inputs.

| Layers | Concept (J-lens) | Concept, prompt-centred | Floor: shuffled prompts | Raw residual | Floor-to-tied position |
|---|---|---|---|---|---|
| early 1-5 | 0.19 | 0.15 | 0.11 | 0.19 | 10% |
| **middle third 12-23** | **0.07** | 0.08 | 0.02 | 0.11 | **5%** |
| late 23-31 | 0.21 | 0.17 | 0.08 | 0.20 | 14% |
| last 32-35 | 0.07 | 0.05 | 0.05 | 0.10 | 2% |
| ALBERT (tied), any pair | 1 (by construction) | 1 | 0.43 | 1 | 100% |

- Updates are non-trivial in size: 0.3-0.7 of the residual norm at every layer after the first.
- The faintly bright patch in the heatmap is late (layers ~23-31), not middle. It is weak (14% of the way to tied), and part of it is prompt-independent: the shuffled-prompt floor rises there too.
- Raw space agrees with concept space, so the J-lens's verbalisable-slice limit is not hiding a similarity.

## Mini 2: can one layer stand in for its neighbour?

500 prompts, all answered correctly by the unmodified model. The figures are the middle third (window start 12-23); edges are shown at the end.

| Manipulation | KL | Accuracy | Random push of the same size (KL / acc) |
|---|---|---|---|
| repeat A in B's place (k=2) | 0.17 | 0.91 | 0.08 / 0.94 |
| skip B (k=2) | 0.10 | 0.93 | 0.05 / 0.96 |
| swap A, B | 0.07 | 0.95 | |
| repeat l four times (k=4) | 1.87 | 0.50 | 1.10 / 0.68 |
| skip three of four (k=4) | 0.28 | 0.87 | 0.12 / 0.92 |
| **ALBERT:** repeat / skip (k=2) | 0 / 0.17 | 1.00 / 0.90 | |
| **ALBERT:** repeat / skip (k=4) | 0 / 1.96 | 1.00 / 0.41 | |

- **Edge contrast:** swapping the first or last pair gives KL 11.6 / 10.8, and repeating at the first window gives KL 1.2. The edges are specialists, as expected.
- **Repeat vs skip, layer by layer:** repeat is worse than skip at almost every depth, not just on average (per-layer table: `results/mini2/mini2_arrays.npz`). The skip/repeat KL ratio is 0.57 at k=2 and 0.15 at k=4. The tied model would be infinite: repeat is exact and skip is not.
- Swaps are cheapest at layers 25-30 (KL 0.02-0.03), which overlaps Mini 1's faint late block. Even there, repeat still loses to skip (e.g. layer 26: 0.14 vs 0.08).

## Mini 3: what the tied model looks like

ALBERT used 790 prompts with the answer as a [MASK] slot (the first 500 for Mini 2). Two numbers are fixed by construction: same-input cosine is 1, and repeat or swap equals the normal run (KL ~1e-9). These check the pipeline rather than measure anything. The informative ALBERT numbers are:

- Skip costs KL 0.17 (k=2) or 1.96 (k=4). At k=2 that is close to Qwen's middle band (0.10); at k=4 it is far larger (Qwen: 0.28). Removing passes from a genuinely iterated computation compounds; removing middle blocks from Qwen barely does.
- Consecutive passes on their own inputs are **anti-correlated** (cosine −0.36 at separation 1, then alternating sign). So a genuinely repeated operation does not look like "consecutive updates point the same way"; it partly oscillates. This is why the same-input comparison, not the natural-input one, is the right Mini 1 test.

## Mini 4: one-step Jacobians (structural version of Mini 1)

The per-block update Jacobians U_l = ∂(attention + MLP output)/∂(block input) were averaged over 64 WikiText prompts × all valid positions. Split-half reliability is r = 1.00 for every measure: these are properties of the weights, not of the prompts.

| Layers | Concept Frobenius cosine | Raw Frobenius cosine | Read / write subspace overlap (random = 0.025) |
|---|---|---|---|
| 6-22 | **0.24** | 0.39 | 0.08 / 0.09 |
| middle third 12-23 | 0.21 | 0.35 | 0.11 / 0.12 |
| late 23-31 | 0.01 | 0.04 | 0.06 / 0.07 |

- **This is the most similarity anything showed.** The early-middle blocks (~5-22) share part of their linear sensitivity structure, with read/write subspaces 3-5x above chance, matching the raw-weight baseline (below).
- **But it does not carry through to behaviour.** The same blocks make dissimilar updates on real inputs (Mini 1, 0.05) and can't substitute for each other (Mini 2). And the late block, the one place Mini 1 saw some similarity, has no structural similarity at all.
- *Hypothesis, not tested:* the shared Jacobian structure may be dominated by large-magnitude "infrastructure" directions (normalisation, attention-sink and massive-activation channels) that every block handles alike, while the content-carrying part differs.
- **Changed from the plan:** the plan's concept-to-concept matrix P_l U_l P_{l-1}⁺ turned out to be unusable. The J-lens concept maps are badly conditioned (smallest/largest singular value ~1e-7 in early layers), so the pseudo-inverse was dominated by directions the lens barely reads: 0% of its energy fell on the top 256 concept directions, and the similarity swung from 0.00 to 0.22 with the cutoff. It was replaced by Mini 1's shared-readout cosine, which needs no inverse. Details are in `recurrence/mini4_one_step_jacobian.py`.
- Mini 4 ran on the 4090 in 50 min; no A100 was needed.

## Raw-weight baseline (a co-author's point)

Layers were compared with products that cancel each layer's arbitrary internal ordering. These are OV, QK and MLP = W_down·W_up; W_down·W_gate isn't invariant to neuron sign flips, so it was dropped.

| | early | middle | late | adjacent |
|---|---|---|---|---|
| OV | 0.06 | 0.07 | 0.01 | 0.07 |
| QK | 0.09 | 0.20 | 0.38 | 0.36 |
| MLP | 0.25 | 0.33 | 0.00 | 0.26 |

Similarity decays smoothly with layer separation, the same shape as Mini 4. The caveat that shared infrastructure directions could drive QK and MLP applies here too.

## Caveats

- **The plan's three:** "approximately the same" is a degree; this is depth, not time; and the J-lens sees only the verbalisable slice. Raw space was checked alongside and agrees.
- **The tied control is cross-architecture:** ALBERT is a post-LN masked-LM encoder with 12 passes. It shows what a repeated operation looks like; it is not a matched toggle.
- **One model** (Qwen3-4B) and **one task** (factual recall).
  - The prompt set is 1000 items the model answers correctly: 783 from ROME known_1000 and 217 from CounterFact, across 32 relations, each with three same-relation worked examples.
  - Mini 1 and Mini 2 look only at the answer position.
- **Concept metric:** "concept space" here is the centred change in vocabulary logits, read through the J-lens at the block's output depth (J_m for block m; see the lens-depth note in RESULTS_ROUND2.md, which corrects the wording of this report's first version). That is our operationalisation of "project onto J-lens concept directions".
- **Model choice:** Qwen3-4B, not Qwen3.5-4B. Qwen3.5-4B is a hybrid (24 linear-attention + 8 full-attention layers), which would put an architecture stripe into every layer comparison.
- **Earlier filter bug:** an early version of the prompt filter read garbled logits (jlens's `forward()` output is already final-normed, so `unembed()` normed it twice). It was caught and fixed before any mini ran; see PROGRESS.md.

## Cost

One RTX 4090 pod for ~5.1 h (02:40-07:45 UTC), covering setup, the prompt set, all smoke tests and the full runs. The minis themselves ran in parallel in ~1.3 h. The pod is stopped and had no volume, so nothing is left on it. Mini 4's raw Jacobians (1.9 GB) were not copied back because the link was too slow; regenerating them takes ~50 GPU-min.
