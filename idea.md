# Group fairness and adversarial debiasing: brief and research directions

Handoff for a Claude Code session. Scope: centralized supervised learning. No federated or split learning.

## 1. The idea in one paragraph

A model predicts Ŷ. The true label is Y. A protected variable is Z. Group fairness asks whether Z changes how Ŷ behaves. The definitions differ in which people you compare.

| Criterion | Condition | Plain words |
|---|---|---|
| Demographic parity | Ŷ ⊥ Z | Equal selection rates |
| Equality of odds | Ŷ ⊥ Z, given Y | Equal TPR and equal FPR |
| Equality of opportunity | Ŷ ⊥ Z, given Y = y | Equal rate for one class, usually TPR |

All three look only at (Ŷ, Y, Z). They say nothing about how the model reached Ŷ. When base rates differ, a perfect predictor satisfies equality of odds and violates demographic parity.

## 2. Adversarial debiasing (Zhang et al., 2018)

A predictor with weights W learns Y. An adversary tries to recover Z from the predictor's output. The predictor is updated along

    ∇_W L_P − proj_{∇_W L_A} ∇_W L_P − α ∇_W L_A

The projection removes the part of the task gradient that would help the adversary. The α term actively hurts the adversary.

The adversary's input picks the criterion:

- Ŷ only: demographic parity
- Ŷ and Y: equality of odds
- Ŷ, on examples with Y = y only: equality of opportunity

Check these equations against the paper before implementing.

## 3. Recent work

From a quick search on 2 Dec 2026, read mostly as excerpts. Not a systematic review.

- Label prevalence shift, equalized odds vs demographic parity: https://arxiv.org/abs/2602.05144
- Compatibility of statistical parity and equalized odds: https://arxiv.org/pdf/2601.19035
- Counterfactual post-processing (CAFP): https://arxiv.org/abs/2604.07009v1
- Optimal-transport penalty for boosted trees (OT-FairBoost): https://arxiv.org/abs/2607.28014
- Procedural fairness through group counterfactual explanations: https://arxiv.org/html/2603.11140
- Adversarial debiasing on a small diabetes dataset, mixed results across seeds: https://pubmed.ncbi.nlm.nih.gov/42539795/
- Fairness for multi-category treatment rules: https://arxiv.org/abs/2611.27894
- Fairness-constrained reward models (Faro): https://arxiv.org/html/2602.07799v1
- Intersectional fairness in LLMs: https://arxiv.org/abs/2604.20677

## 4. Candidate directions

These are hypotheses. Novelty is unchecked for all of them.

**A. When is adversarial debiasing unstable?**
Question: how much does the fairness gap vary with seed, α, adversary capacity and group size?
First test: many seeds on a standard dataset, with and without the projection term.
Risk: reads as a benchmarking paper unless it explains the cause or fixes it.

**B. Equality of odds under biased labels**
Question: if Y is flipped at group-dependent rates, how far is the true gap from the measured one?
First test: inject controlled label noise, train on noisy Y, evaluate on clean Y.
Risk: label-noise fairness likely has substantial prior work. Search first.

**C. Fairness under deployment shift**
Question: what happens when P(X | Y, Z) also moves, so error-rate invariance no longer holds?
First test: reproduce the prevalence-shift behaviour, then break its assumption.
Risk: must be clearly separated from the February 2026 paper.

**D. Same outputs, different mechanisms**
Question: can adversarial debiasing meet equality of odds while still relying on proxies for Z?
First test: synthetic data with a known proxy, then measure feature reliance before and after.
Risk: needs a defensible measure of reliance.

Suggested start: A. It is cheap, and its code supports B to D.

## 5. First task for the coding session

1. Search prior work on direction A and report what already exists.
2. Build a baseline classifier and the adversarial version on UCI Adult (Z = sex).
3. Report accuracy, demographic parity gap, TPR gap and FPR gap, with mean and spread over at least 10 seeds.
4. Compare against a simple post-processing baseline (Hardt et al., 2016).
5. Keep training code Kaggle-compatible, with checkpointing and CSV logging.

## 6. Cautions

- Report both TPR and FPR gaps. One alone hides failures.
- Report subgroup counts. Small cells make gaps noisy.
- Tune on validation data only.
- UCI Adult has known limitations. Confirm findings on a second dataset such as ACS PUMS.

## Core references

- Hardt, Price, Srebro (2016). Equality of Opportunity in Supervised Learning.
- Beutel et al. (2017). Data Decisions and Theoretical Implications when Adversarially Learning Fair Representations.
- Zhang, Lemoine, Mitchell (2018). Mitigating Unwanted Biases with Adversarial Learning.
- Barocas, Hardt, Narayanan. Fairness and Machine Learning.