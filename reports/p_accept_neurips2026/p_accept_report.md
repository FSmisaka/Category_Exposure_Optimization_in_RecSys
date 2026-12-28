# P-Accept Evaluation Report: Causal Methods for Category Exposure Optimization in Recommender Systems

> **Protocol Status:** `STANDARD PROTOCOL VERIFIED` · `K=10` `topic_matched` peers · `M=3` permutations · vision `ON` · bidirectional A/B+B/A pairwise `ON` · mean topic similarity `0.050` · Peer sources Official PDF 10

> **[!] SANITY CHECK (WARN):** Peer alignment inconclusive (Spotlight vs. Poster/Main): 31.2% concordance (5/16 pairs, Somers' D=-0.38, exact perm p_upper=0.7778, p_lower=0.2444).

## Executive Verdict & Positioning

### Positioning: **Borderline Accept**  |  $P(\text{Accept}) = \mathbf{30.4\%}$ *(90% CI: [11.2%, 64.7%])*  |  Single-Shot Lottery $P_{\text{1-shot}} = \mathbf{30.7\%}$

```text
[ Reject ] ── [ Borderline Reject ] ── [ ★ BORDERLINE ACCEPT ★ ] ── [ Accept ] ── [ Strong Accept ]
```

> **Takeaway:** Right around the venue cutoff; outcome will depend heavily on reviewer assignment and rebuttal execution.

| Metric | Value | Interpretation |
| :--- | :--- | :--- |
| **$P(\text{Accept})$ (Oracle Consensus Merit)** | **30.4%** *(90% CI: 11.2%–64.7%)* | **1.18×** the NeurIPS base rate (25.8%) — de-noised probability of clearing the consensus bar ($s^* > \tau^*$, removing committee lottery noise $v_v/m_v$) |
| **Single-Shot Committee Lottery ($P_{\text{1-shot}}$)** | **30.7%** *(90% CI: 17.8%–50.9%)* | Expected single-submission outcome under noisy $m$-reviewer committee variance ($v_v/m_v$; Arbuzov et al., 2026) |
| **Positioning Tier** | **Borderline Accept** (`+0.23` log-odds lift) | Cutoffs at NeurIPS: Rej `<11.6%` · B-Rej `<29.0%` · B-Acc `<56.9%` · Acc `<75.8%` · Strong `≥75.8%` & Stage 2 `>50%` |
| **Target Venue** | **NeurIPS** ($\pi_v = 25.8\%$ · review noise $v=2.85, m=3.5$ ($\gamma_v=0.970$)) | Benchmarked against $K = 10$ accepted NeurIPS 2025 peers ($M = 3$ permutations) |
| **Offline Evaluator** | `codex-cli:gpt-5.6-luna` | Strictly blind & offline (zero web search, automated leak audit passed) |
| **Signal Breakdown** | Listwise `62.2%` · Direct Pairwise `6.2%` | Fused with pairwise weight $\alpha_{pw} = 0.35$ |
| **Expected Scientific Contribution ($U_{harm}$)** | **`62.8%`** ($V=47\%$, $H=96\%$) | Supermodular $V \times H$ index preventing spotless zero-delta toys from outscoring imperfect real work · anti-toy guard `0.74` |
| **Peer Alignment (Sanity Check)** | **31.2%** (`D=-0.38`, 5/16 pairs) | Gate `WARN` (INCONCLUSIVE) · exact perm `p=0.7778` (Spotlight `#6.7` · Poster `#5.2`) |

---

## Dimension Standing vs. 10 Accepted NeurIPS 2025 Peers

| Dimension | Peer Percentile | Visual Standing | Mean Rank (of 11) | Assessment |
| :--- | :---: | :--- | :---: | :--- |
| **Novelty** | **46.7%** | `██████░░░░░░` | 6.33 | Near cutoff (below median) |
| **Methodology** | **93.3%** | `███████████░` | 1.67 | Top quartile of accepted |
| **Experiments** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |
| **Clarity** | **56.7%** | `███████░░░░░` | 5.33 | Above accepted median |
| **Veto Resistance** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |
| **Overall** | **70.0%** | `████████░░░░` | 4.00 | Above accepted median |

- **Plackett-Luce Latent Margin ($\Delta_{PL}$):** `+1.478`
- **Novelty-Prioritized Plackett-Luce Margin ($\Delta_{PL,w}$):** `+0.820`
- **Symmetric Borda Mean ($m$):** `0.7778`
- **Permutation Stability ($\sigma_{perm}$):** `0.100`

---

## Direct Head-to-Head Pairwise Verification (Advocate + Skeptic · SRSWOR)

- **Record vs. SRSWOR Accepted Anchors (`#3 / #7 / #10`):** **1 / 3 wins** (`\hat{Q}_C = 30%`, exact 90% hypergeometric CI `[10%, 80%]`, SE `29.2%`, scoreless binary adjudication) · A/B+B/A swap-consistent `100%`

| Anchor Peer | Outcome | A/B Votes | Verdict Summary |
| :--- | :---: | :---: | :--- |
| `NEURIPS2025_1mILyDyPDf` | **LOSS** | `Ref / Ref` | Under E[H * Delta V], Paper_B's broader capability and frontier relevance, including reported industrial improvement, yield greater expected scientific contribution despite localized unsupported claims. Paper_A's credible deltas do not overcome its lower-consequence, largely replay- and simulation-bound scope. |
| `NEURIPS2025_cWEssTIwG5` | **LOSS** | `Ref / Ref` | Under the consequence-first rule, Paper_B advances a substantive external modeling bottleneck and demonstrates robust direct-rival improvements across standard and longer-context settings. Paper_A remains credible but its strongest causal and mechanism conclusions are more narrowly supported, so Paper_B has the higher expected contribution after claim survivability is accounted for. |
| `NEURIPS2025_xKmlBQhgI4` | **WIN** | `Cand / Cand` | Paper_A wins because its verified delta addresses a substantive policy-learning bottleneck and yields a transferable explanation of when different intervention paradigms are valuable, while its caveats do not defeat the primary gains. Paper_B is credible but primarily an incremental empirical architecture improvement, so its expected scientific contribution is lower after weighting capability gain by claim survivability. |

- **Context-Isolated 3-Step Arbitration (`Prosecutor → Defender → Judge`):** ACTIVE (v41_full_3step_arbitration; value_credibility_gap(|r_V - r_H|=0.50>=0.30); stage_b_c_disagreement(|r_ov - pw|=0.40)) · diagnostic triangle curl ratio `0.00`

---

## Peer-Comparative Diagnostics & Actionable Revisions

- **Champion Defense (`solid`):** The manuscript reports when whole-list forests outperform category-level UpliftRec variants and MeanShare, and when category-level Expected Hit Gain remains preferable, as exposure selectivity, cross-group effects, and heterogeneity in viewer preferences change.
- **Veto Risk / Fatal Flaw Audit (`minor`):** KuaiRec replay holds recorded feedback fixed, so the main experiment directly evaluates ranking changes but not whether swapping surrounding videos changes future responses.

### Stage A Factual Skeleton Audit (`v4_1`)

- **Soft Routing Hypotheses (overridable in Stage C):** `strict_novelty_ruler` · `hybrid` · `light_or_medium_compute`
- **Core Claim:** The manuscript compares category-level response estimation and whole-list target-mix learning for reranking ten-video recommendation lists under varying exposure logs. On KuaiRec replay and controlled simulations, whole-list forests generally improve over MeanShare and category-level baselines when list composition affects responses across groups, while Expected Hit Gain is strongest when repetition effects remain within one group.
- **P1 Minimal-Baseline Delta:** strong_prior: +3.357; 95% interval [2.481, 4.192]
- **P2 Assumption Perturbation:** Relaxing fixed replay feedback toward randomized surrounding-video interventions would allow cross-group response effects to be measured, but the manuscript does not execute this intervention for either method or baseline. Relaxing the overlap requirement by reducing exposure selectivity changes observed mix diversity and the reported forest-versus-UpliftRec gaps, but the equal-sized uniform-log resampling did not consistently reproduce the narrowing.
- **P3 Causal Replacement:** [supported] Learned viewer-specific target mix versus the MeanShare population-average target.: MeanShare +1.972 NDCG@10 ×1,000 over the original ranking; FC +5.753 and NL +5.353 in the aggregate Table 3 columns, with FC another +3.782 and NL another +3.382 over MeanShare using unrounded scores.
- **Input Visibility:** body `23094`/`23094` chars (truncated=`False`) · appendix `0` chars

### Where Your Draft Beats Accepted Peers
- [C1 vs strong_prior] NDCG@10: +3.357; 95% interval [2.481, 4.192]
- [C1 vs naive_one_line] NDCG@10: FC gained another +3.782 over MeanShare using unrounded scores
- [C3 vs same_budget] Median paired NDCG@10 gap, ×1,000: The FC−EHG median gap decreases from 2.421 to 0.560 to 0.316 as logging becomes more selective
- [C4 vs stripped_core] Expected hits per ten videos: FC improves expected hits relative to the quality ranking by +0.241 and +0.314 in the two simulation environments

### Highest-Leverage Gaps & Revision Priorities
1. [UNSUPPORTED | localized_caveat | C3] The matched uniform-log subsampling experiment with scores fixed for four backends did not consistently reproduce a shrinking forest lead. (Path: Selective logging reduces observed mix diversity -> forest-versus-UpliftRec gaps narrow -> reduced diversity is not established as the cause)
2. [SCOPE_LIMITED | localized_caveat | C1] KuaiRec replay holds recorded feedback fixed, so the main experiment directly evaluates ranking changes but not whether swapping surrounding videos changes future responses. (Path: Fixed replay labels -> observed ranking metric differences without response adaptation to list composition -> limited scope for claims about platform-level causal list effects)
3. [SCOPE_LIMITED | localized_caveat | C4] The within-group and whole-list mechanism results use simulated known response probabilities and are not directly identified from KuaiRec replay. (Path: Controlled response functions -> method ordering in two simulations -> evidence for the corresponding mechanism classes rather than general real-platform behavior)
4. [UNOBSERVABLE | none | C1] Appendices A.1, A.3-A.5, B.1-B.4, and C.2-C.4 are referenced but not included in the supplied manuscript body. (Path: Omitted appendix details -> unavailable verification of support, fallback, and interval implementation -> reproduction details)

### Blind Comparative Standing Notes
1. The strongest methodological study of regime-dependent policy choice, with unusually direct controls and mechanism-matched simulations, but limited paradigm novelty and replay-based causal scope cap its ceiling.
2. The work offers unusually disciplined mechanism-matched comparisons and useful boundary findings, but its algorithmic novelty and real-platform causal reach are more limited than the higher-consequence advances.
3. The strongest conditional policy-learning contribution, with careful matched controls and an informative mechanism boundary, but its key causal effects remain simulated or obscured by fixed replay feedback.

---

## Reference Pool & Protocol Receipt

| # | Accepted Peer | Tier | Blind Rank | Pages | Topic Sim | Source |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | MTRec: Learning to Align with User Preferences via Mental Reward Models | Poster | `#3.3` | 21 | `0.104` | Official PDF |
| 2 | TranSUN: A Preemptive Paradigm to Eradicate Retransformation Bias Intrinsically from Regression Models in Recommender Systems | Poster | `#1.0` | 37 | `0.043` | Official PDF |
| 3 | Tree of Preferences for Diversified Recommendation | Poster | `#9.3` | 30 | `0.048` | Official PDF |
| 4 | Counterfactual Implicit Feedback Modeling | Poster | `#2.7` | 24 | `0.060` | Official PDF |
| 5 | Fine-grained List-wise Alignment for Generative Medication Recommendation | Spotlight | `#3.7` | 25 | `0.029` | Official PDF |
| 6 | TV-Rec: Time-Variant Convolutional Filter for Sequential Recommendation | Poster | `#7.0` | 29 | `0.032` | Official PDF |
| 7 | Negative Feedback Really Matters: Signed Dual-Channel Graph Contrastive Learning Framework for Recommendation | Poster | `#5.7` | 30 | `0.060` | Official PDF |
| 8 | HPSERec: A Hierarchical Partitioning and Stepwise Enhancement Framework for Long-tailed Sequential Recommendation | Poster | `#7.0` | 24 | `0.050` | Official PDF |
| 9 | Graph-Theoretic Insights into Bayesian Personalized Ranking for Recommendation | Poster | `#5.7` | 29 | `0.025` | Official PDF |
| 10 | Path-Enhanced Contrastive Learning for Recommendation | Spotlight | `#9.7` | 27 | `0.047` | Official PDF |

---

*Note: Reported $P(\text{Accept})$ is the de-noised Oracle Consensus Merit probability—removing human $m$-reviewer lottery noise ($v_v/m_v$; Arbuzov et al., 2026) to estimate the probability that your manuscript clears the deterministic infinite-reviewer quality bar ($s^* > \tau^*$) while preserving the exact venue base rate $\mathbb{E}[P(\text{Accept})] = \pi_v$. Single-Shot Committee Lottery $P_{\text{1-shot}}$ shows the attenuated single-submission probability including human committee noise.*
