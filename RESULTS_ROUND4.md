# Recurrence round 4: the same step in different directions

Run 11 Nov 2026 on one A100 (Llama-3.1-8B-Instruct, Qwen3-8B, and Huginn-0125 as the looped reference). Plan: the Claude Doc "Plan: do LLM layers repeat a step in disguise?". Code: `recurrence/dirblind.py`, `r4_main_test.py`, `r4_huginn.py`, `r4_report.py`, `run_round4.sh`. Numbers: `results/round4/` (`verdict.json`, `<model>/main_test/main_test.json` and `matrices.npz`, `cross_model.json`).

## Headline

**The main test fails in both 8B models.** Middle layers do not repeat each other's step along different directions any more than an unrelated operation on the same content would. A model that really loops (Huginn) clears the same bar easily.

The test asks whether nearby middle layers (up to 3 apart) change the residual in ways that match after an arbitrary rotation. It uses two direction-blind measures:
- **CKA:** debiased linear CKA across prompts.
- **Rotation match:** the best rotation, fitted on half the prompts and scored on the other half.

Each score is compared with a **content floor**: the same measure between one layer's change and a random linear map of the other layer's input. It answers "how alike would the layers look if they did unrelated things to the same prompt?". *Margin* is the share of the room between that floor and 1 (identical) that a score covers.

| Nearby middle pairs (mean) | CKA | Content floor | Margin | Rotation match | Content floor | Margin |
|---|---|---|---|---|---|---|
| Llama-3.1-8B-Instruct (layers 10–20, 892 prompts) | 0.891 | 0.892 | −0.01 | 0.887 | 0.892 | −0.05 |
| Qwen3-8B (layers 12–23, 903 prompts) | 0.883 | 0.871 | +0.09 | 0.896 | 0.892 | +0.04 |
| **Huginn-0125, passes 11–21 (826 prompts)** | 0.706 | 0.332 | **+0.56** | 0.718 | 0.511 | **+0.42** |

- **The pass bar** was at least half of Huginn's margin: 0.28 for CKA and 0.21 for the rotation match. Neither 8B model is close.
- **The shuffled-prompt floor is about 0 everywhere.** Against it alone, both 8B models would have "passed" with ~0.89. The content floor exists because of this. While building, a synthetic test showed that two different operations on the same content score ~0.8 against a shuffled floor of 0. A genuine repeat on content that has moved to new directions scored 1.0 against a content floor of 0.84.
- **Layer by layer** (adjacent pairs, CKA margin):
  - **Llama:** −0.88 to +0.22. None of the 27 nearby pairs reaches the bar.
  - **Qwen:** adjacent layers 12–18 reach +0.29 to +0.45, and 7 of 30 nearby pairs reach the bar. In absolute terms this is only 0.01–0.03 of CKA, because Qwen's floors are 0.88–0.95. Round 3 found an identity-like, content-free part in every Qwen layer (its MLP weights and its uniform damping). That could produce exactly this, but it is untested (see Not run).
  - **Huginn:** +0.70 to +0.91 on every adjacent pair.
- **Sanity check, all three models:** a layer compared with a randomly rotated copy of itself scores CKA 1.000, rotation match 1.000, profile gap ~1e-14.

## A change to how the pass rule is applied

The plan's rule was "at least halfway from the floor to Huginn's score". That assumes Huginn's score sits above the 8B models' floors, and it does not. The 8B models' layer changes share much more prompt structure (content floors 0.87–0.89) than Huginn's passes (0.33–0.51), so Huginn's raw scores (~0.71) sit *below* the 8B floors and "halfway" points downward.

The rule is therefore applied as its intent reads: "beat your own floor by at least half as much as a real loop beats its own". The literal numbers are kept in `verdict.json` (`literal_*`, `literal_rule_applicable: false`). This was decided after seeing the data and should be read that way. The outcome does not depend on it: no reading has the 8B models anywhere near Huginn's margin.

## Other results

- **Reaction-map profiles (rule-out only).** Nearby-pair profile gaps are 0.032 (Llama) and 0.052 (Qwen). Huginn's profiles came back NaN: the GPU singular-value routine failed on its shrink-removed 5,280-wide maps, while the same maps passed the sanity check without the shrink removed. So there is no Huginn threshold, and the rule-out was skipped. It cannot change a fail. `dirblind.energy_curve` now falls back to the CPU; a rerun of Huginn's profiles alone would cost ~$0.30.
- **Two different models, same prompts** (reference only, not a floor; 837 shared prompts, middle layers): Llama vs Qwen CKA 0.72 (0.73 at matched depth), rotation match 0.80. Two unrelated networks' middle layers look about as alike as Huginn's passes do in absolute terms. That is why absolute scores cannot be compared across models, and why the comparison is made against each model's own content floor.

## Dropped after the smoke test: the two-step probe and the side check

The two-step probe was meant to find the layers doing lookup 1 and lookup 2 of "Where was the author of *Hamlet* born?" and compare them. The smoke test on 150 questions per model showed that lookup 1 cannot be located:
- **The lens:** at the end of the first phrase, the middle entity rarely reached the J-lens top 100, because the lens reads that position's next-word prediction (" was").
- **Patchscopes** (an identity prompt, as in Biran et al. 2024): the middle entity's best rank was mostly 10–1,800, at scattered depths. It was top 1 in only 2 of 15 questions.
- **Shortcuts are the likely reason.** The models probably answer many of these questions without the first lookup (Toyota → Japan without "Akio Toyoda"), so there is often no second instance of the step to compare.
- **Few usable questions.** Only 4–6% of questions came out fully right (both one-step parts and the two-step question).

Lowering the detection bar after seeing this would have been fishing, so the probe is recorded as not feasible as designed. The side check (forcing a loop by back-patching) was dropped with it: it measures only capacity, and its question set came from the probe's filter.

A rework would need questions that block shortcuts and a validated way to find the middle entity. It is worth doing only if a main test passes.

## Pipeline checks

| Check | Result |
|---|---|
| Synthetic tests of the measures (Mac) | Rotated copy 1/1/0; unrelated data ~0 (debiased CKA stays ~0 at small n); different steps on the same content at or below the content floor; a repeat on moved content 1.0 vs content floor 0.84 |
| Every script end to end on tiny random models, and the Huginn script on a stand-in with Huginn's interface | Pass |
| Smoke run of every step at tiny sizes on the real models before the full run | Main stage passed (after one fix: Huginn's transformers 4.x install cannot import `datasets`, so the WikiText prompts are now saved first); probe stage dropped (above) |
| Rotated-copy sanity check on the real runs | Exact in all three models |
| Results pulled and checksummed | 31/31 files verified |

## Caveats

- **Little room above the floor in the 8B models.** Their content floors are 0.87–0.96 (CKA is dominated by the top few directions of variation across prompts, which every layer's change shares), so the room above them is 0.04–0.13 of CKA. The synthetic test showed a genuine repeat still clears such a floor (1.0 vs 0.84), and Huginn clears its own by 0.37. Still, the 8B result says "no larger than 0.01–0.03 of CKA above content" rather than "exactly zero".
- **Linear measures.** A step that is the same only in a nonlinear sense could be missed.
- **One task, one position, two sizes.** One-step facts at the answer position; 8B models only. The 32B/70B scale checks were conditional on a pass and were not run.
- **The pass rule was applied in its margin form,** decided after seeing that the literal form does not apply (above).

## Not run

- **Identity floor for Qwen's adjacent layers 12–18:** do their modest margins come from the identity-like part found in round 3? This needs the per-prompt updates, which were on the pod's disk and are gone when the pod stops. Recomputing costs about $0.50.
- **Huginn's reaction-map profiles,** after the CPU fallback (~$0.30). Rule-out only.
- **Two-step probe rework,** and the 32B/70B checks (both conditional on a pass).

## Cost

$2.07 (Runpod balance $133.51 → $131.44): one A100 SXM 80 GB (`ujo292erqlmvgh`, $1.79/h) from 13:50 to 15:00 UTC. That covers setup, a first smoke run that caught the Huginn import problem and the probe's failure, the probe diagnostics, and the full main stage (Llama 20 min, Qwen 21 min, Huginn 4 min). The pod is stopped.
