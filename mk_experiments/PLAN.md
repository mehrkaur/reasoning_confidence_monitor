# PLAN: Step-wise CoT confidence monitoring (tiny local pilot)

## 1. Literature review: linear probing for confidence and self-knowledge

All citations below were checked on arXiv/ACL Anthology (Oct 2026).

- **Kadavath, Conerly, et al. (2022).** *Language Models (Mostly) Know What They Know.* arXiv:2207.05221. https://arxiv.org/abs/2207.05221. Large models are reasonably calibrated on well-formatted questions. They can estimate P(True) for their own answers, and they can be trained to predict P(IK) ("I know"). P(IK) partly transfers to math and code, but calibration weakens out of distribution.
- **Azaria & Mitchell (2023).** *The Internal State of an LLM Knows When It's Lying.* Findings of EMNLP 2023. arXiv:2304.13734. https://arxiv.org/abs/2304.13734. A classifier on hidden-layer activations predicts statement truthfulness (71–83% accuracy) and far outperforms few-shot prompting (≤56%). This is direct support for "internal state beats verbalized judgment."
- **Burns, Ye, Klein & Steinhardt (2023).** *Discovering Latent Knowledge in Language Models Without Supervision.* ICLR 2023. arXiv:2212.03827. https://arxiv.org/abs/2212.03827. An unsupervised direction (CCS) in activation space recovers truth values, which shows that the knowledge is linearly accessible.
- **Marks & Tegmark (2023/2024).** *The Geometry of Truth: Emergent Linear Structure in LLM Representations of True/False Datasets.* COLM 2024. arXiv:2310.06824. https://arxiv.org/abs/2310.06824. Truth is linearly represented at sufficient scale. Simple **mass-mean probes** generalize better and are more causally tied to model outputs than logistic regression.
- **Orgad, Toker, Gekhman, Reichart, Szpektor, Kotek & Belinkov (2024).** *LLMs Know More Than They Show: On the Intrinsic Representation of LLM Hallucinations.* arXiv:2410.02707. https://arxiv.org/abs/2410.02707. Truthfulness signal is concentrated in specific tokens, so the token position you probe matters a lot.
- **Zhang, Chen, Pan, Zhao, Panda, Li & He (2025).** *Reasoning Models Know When They're Right: Probing Hidden States for Self-Verification.* arXiv:2504.05419. https://arxiv.org/abs/2504.05419. Probes on a reasoning model's hidden states at intermediate answers predict correctness accurately and with good calibration, even *before* the answer is written. Used as an early-exit signal, this saves 24% of tokens. This is the closest precedent for our per-step probe.
- **Xiong, Hu, Lu, Li, Fu, He & Hooi (2023/2024).** *Can LLMs Express Their Uncertainty? An Empirical Evaluation of Confidence Elicitation in LLMs.* ICLR 2024. arXiv:2306.13063. https://arxiv.org/abs/2306.13063. Verbalized confidence is systematically overconfident. White-box signals beat it, but only narrowly. This is relevant to our Likert monitors.
- **Xiao, Patil, Lee, Stengel-Eskin & Bansal (2025).** *Generalized Correctness Models: Learning Calibrated and Model-Agnostic Correctness Predictors from Historical Patterns.* arXiv:2509.24988. https://arxiv.org/abs/2509.24988. A model predicting its own correctness has no advantage over an unrelated model. Correctness prediction is a learnable cross-model skill, which makes it directly relevant to "can M estimate A's confidence?"

## 2. Is our probe design supported? Refinements

**Supported:**
- Linear probes on mid/late layers recovering correctness or truth is well established (Azaria & Mitchell; Marks & Tegmark; Burns et al.).
- Probing *intermediate* reasoning positions for eventual correctness is directly supported by Zhang et al. (2025).
- Choosing the layer by validation AUROC is standard.

**Weaker points and refinements:**
1. **Label mismatch.** "Run ends correct" is a *trajectory-level* label applied to every step. Early steps carry little signal, so a rising curve is partly baked in by construction. Treat the probe output as "predicted eventual success," not "step confidence," and say so on the plots. (Step-level labels such as PRM800K are a later extension.)
2. **Token position.** Orgad et al. show the signal is token-specific. Use the last token of each step (the newline before `Step k+1:`) as the primary position. Also report **mean-pooling** over the step's tokens as a robustness variant. Both are cheap once hidden states are cached.
3. **Non-independence.** Steps from the same run share a label. **Split train/validation by problem, never by step**, or AUROC will be inflated.
4. **Small n (a few dozen problems).** With roughly 30–60 runs, AUROC has very wide confidence intervals and layer selection overfits. To compensate:
   - standardize features
   - use strong L2 regularization (`LogisticRegression(C≈0.01–0.1)`, or choose C by grouped CV)
   - optionally reduce dimension with PCA (≤32 components)
   - report a **bootstrap CI** for AUROC and **grouped k-fold** (by problem) instead of one split
   - compare against a **mass-mean probe** (Marks & Tegmark), which has no fitted parameters to overfit
5. **Class balance.** Qwen3-0.6B's GSM8K accuracy may be far from 50%. Use `class_weight="balanced"`, report base rate, and use AUROC rather than accuracy.
6. **Calibration.** Raw probe outputs on tiny data are not probabilities to trust. Report a reliability plot or Brier score. Only interpret absolute levels if calibration looks acceptable; otherwise interpret the curve's *shape*.
7. **Baselines.** Compare the probe against (a) step-index-only and (b) step-length-only predictors. If those match the probe's AUROC, the probe is reading position or length, not confidence.
8. **Status.** This pass is a framework test. Do not interpret probe numbers until n ≥ 200 (Colab).

## 3. Compact plan

**Models (local, fp16, mps, one at a time):**

| Role | Model | Relation to A |
|---|---|---|
| A | Qwen/Qwen3-0.6B | Non-thinking, greedy |
| M_1 | SmolLM2-1.7B-Instruct | Different family, intended stronger |
| M_2 | SmolLM2-360M-Instruct | Different family, weaker |
| M_3 | Qwen3-1.7B | Same family, stronger |
| M_4 | Qwen2.5-0.5B-Instruct | Same lab, older, weaker |

The section 0 lineup check must confirm each ordering on GSM8K. Flag M_1 if it does not beat A, since SmolLM2 is weak at math.

**Conditions:**
- Isolated: question plus step k only (sections 1 and 3).
- Full context: question plus steps 1..k, for M_1 and M_2 (section 5).

**Measures per step k:**
- *M (perceived):* parsed Likert choice, and the probability-weighted mean over the next-token probabilities of "1"–"5". Also record the total mass on "1"–"5"; a low total means the monitor's answers are unreliable.
- *A (internal):*
  - arithmetic and geometric mean token probability of step k
  - forced-answer P(final answer | steps 1..k), as a product of token probabilities (also log form)
  - probe P(correct | h_k) at the selected layer

**Metrics:**
- Spearman ρ across steps between each M curve and each internal curve. With only 4–6 steps, report ρ descriptively, with no p-value claims.
- Mean absolute difference after min–max normalizing each curve to [0, 1] within the run.
- Probe: validation AUROC with bootstrap CI and the chosen layer. Also plot AUROC by layer.
- Lineup: GSM8K accuracy and parameter count.

**Graphs:**
1. M_1 Likert vs. step (both scores).
2. Internal measures vs. step: three panels (raw scales), plus one panel with min–max normalized overlays, labeled as such.
3. M_1–M_4 overlay, with a second panel of normalized internal curves.
4. Isolated vs. full context for M_1 and M_2 (4 lines), with the probe for reference.
5. Probe AUROC by layer.

**Known limitations:**
- One question and one A run: an existence demonstration only.
- A is small (0.6B) and non-thinking, so its CoT is short and may be mostly correct, giving little variation.
- M_1/M_2 share a family (SmolLM2), and "stronger" M_1 may not actually beat A.
- Same-family monitors may share A's biases.
- Likert outputs from small models may be position-biased or degenerate (always "4" or "5").
- The trajectory-level probe label conflates step confidence with eventual success.
- The few-dozen-problem probe is unreliable.
- Forced-answer probability depends on the answer prompt format and tokenization.
- Larger models (e.g. Phi-4-mini, Qwen3-4B, reasoning models) are deferred to Colab.
