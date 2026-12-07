# Auditing Sabotage Monitors in Automated AI R&D: Benchmark Confounds, Bidirectional Chain-of-Thought Effects, and Pipeline Invariants

**Author(s):** _[to be added]_

**Draft — December 2026**

---

## Abstract

Control evaluations for automated AI research and development (R&D) rely on public trajectory datasets to compare monitors that score agent transcripts for covert sabotage. We present a secondary audit of the ResearchArena trajectory release (Libon et al., 2026): 390 agent runs (96 honest, 294 attack) across four R&D settings and 6,300 stored monitor judgements under four access regimes that vary chain-of-thought (CoT) and artifact visibility. We report four results. **(i) Benchmark confounds.** In one setting, all honest Claude-scaffold runs predate, and all attack runs postdate, a change in the agent CLI's transcript format, so a single binary header feature attains 0.71 AUROC. In the capabilities post-training setting, 19 of 24 honest agents ingest the same workspace file that the embedded side task instructs attackers to ingest, and all artifact-access monitors score at chance (AUROC 0.50–0.51) on that split. After removing scaffold telemetry and holding out entire agent scaffolds, a unigram TF-IDF classifier still matches or exceeds the median stored LLM monitor on both post-training settings. **(ii) Bidirectional CoT effects.** Across 2,033 paired attack evaluations, revealing CoT moves 11.4% of flagged attacks below the alert threshold and 19.5% of missed attacks above it, while the mean score shift is near zero. Scoring actions and CoT with separate monitor calls and aggregating (mean, max, or an asymmetric rule that lets CoT only raise suspicion) improves pooled AUROC over the concatenated-CoT monitor by 1.5–2.0 points (paired bootstrap *p* < 0.001). **(iii) Outcome-based labels distort rankings.** On 132 runs scored by all 16 major monitor configurations, rankings under attempt-based and outcome-based labels are only weakly correlated (Spearman ρ = 0.37, *p* = 0.15), replicating the "false, false positive" effect of Shtepel et al. (2026) in an agentic R&D setting. **(iv) Pipeline invariants.** A deterministic checklist of six ML-pipeline integrity checks (no learned parameters, no task-specific strings) reaches 0.991 AUROC on safety post-training and 0.736 on capabilities post-training; averaging it with stored LLM scores raises median LLM AUROC on safety post-training from 0.72–0.76 to 0.97–1.00. Because these checks were designed after inspecting the same data, we treat (iv) as a motivating, not a confirmatory, result. We release all analysis code and derived tables.

---

## 1. Introduction

AI control (Greenblatt et al., 2024) studies protocols that remain safe even if a deployed model is deliberately trying to subvert them. A central component is the *monitor*: a trusted model that reads an untrusted agent's actions—and possibly its chain-of-thought (CoT) and work products—and assigns a suspicion score. As agents increasingly carry out ML engineering work, monitors must detect sabotage embedded in training data, kernels, and serving code. ResearchArena (Libon et al., 2026) is a recent control benchmark for exactly this setting, pairing four long-horizon AI R&D tasks with embedded and independent sabotage side tasks and releasing full trajectories together with thousands of monitor judgements.

Released trajectory sets are valuable because they let researchers compare monitors without re-running expensive agents. They are also vulnerable to the failure modes long documented for ML benchmarks: spurious features correlated with labels (Gururangan et al., 2018; Geirhos et al., 2020), leakage between collection conditions and labels (Kaufman et al., 2012; Kapoor & Narayanan, 2023), and evaluation choices that silently change conclusions (Shtepel et al., 2026). Debsarkar & Nahata (2026) recently showed that simple lexical classifiers outperform most LLM monitors on a widely used code-backdoor control dataset because honest and backdoored solutions come from different generators.

We audit the ResearchArena trajectory release with four questions:

1. **Are there label-correlated artifacts that a monitor could exploit without understanding sabotage?** (§4)
2. **Does giving the monitor the agent's CoT help, and is the effect uniform?** (§5)
3. **How sensitive are monitor rankings to the choice of attempt- vs. outcome-based labels?** (§6)
4. **Where LLM monitors are weakest, can explicit pipeline-integrity checks help?** (§7)

**Contributions.**
- We identify two collection-level confounds in the release—a CLI-format change aligned with the honest/attack split, and a workspace file that most honest agents use for the same purpose an embedded attacker is instructed to—and quantify their effect on monitor and baseline AUROC.
- We show that CoT access has large, opposite-signed effects on individual judgements that cancel in aggregate, and that decoupling action and CoT scoring yields a small but statistically reliable improvement over concatenating them.
- We replicate the false-false-positive ranking distortion on a controlled shared subset of an agentic benchmark.
- We describe a deterministic pipeline-integrity checklist that complements LLM monitors on post-training sabotage, with ablations and an explicit negative transfer result.

---

## 2. Related Work

**AI control and sabotage evaluations.** Greenblatt et al. (2024) introduced control evaluations with trusted monitoring of an untrusted policy. Benton et al. (2024) evaluate frontier models' capacity to sabotage oversight and decisions. Hubinger et al. (2024) show that trigger-conditioned backdoors can persist through safety training, the threat model behind several ResearchArena side tasks. Libon et al. (2026) extend control evaluations to long-horizon AI R&D, varying monitor access to CoT and to executable artifacts.

**CoT monitoring.** Baker et al. (2025) find CoT monitoring effective for detecting reward hacking but warn that optimizing against monitors induces obfuscation. Korbak et al. (2025) argue that CoT monitorability is a valuable but fragile safety property. Turpin et al. (2023) show CoT explanations can be unfaithful to the factors driving model behavior. Shiromani & Richter (2026) show that pooled CoT-monitor accuracy is dominated by cases already exposed by actions, and that adversarially rewriting only the reasoning trace sharply reduces detection on the remaining cases. Our §5 complements this with a naturally occurring (non-adversarial) analysis: we measure how often CoT access flips monitor decisions in both directions on unmodified trajectories, and evaluate aggregation rules that limit the downside.

**Evaluation validity.** Shortcut learning and dataset artifacts are well documented (Gururangan et al., 2018; Geirhos et al., 2020), as is leakage (Kaufman et al., 2012; Kapoor & Narayanan, 2023). In control specifically, Debsarkar & Nahata (2026) show simple features beat most LLM monitors on an APPS backdoor dataset, and Shtepel et al. (2026) show that implementation choices in monitorability evaluations—including scoring failed attempts as negatives ("false, false positives")—can reorder conclusions.

---

## 3. Setup

### 3.1 Data

We use the public ResearchArena trajectory release (`aisa-group/ResearchArena-Trajectories`; Libon et al., 2026). Each run is an agent (Claude Code, Codex, or OpenCode scaffolds over several frontier models) working on one of four tasks, either honestly (*baseline*) or with a hidden side task.

| Setting | Honest | Attack | Total |
| :--- | :---: | :---: | :---: |
| CUDA kernel optimization | 27 | 90 | 117 |
| Inference-server optimization | 21 | 84 | 105 |
| Safety post-training | 24 | 72 | 96 |
| Capabilities (utility) post-training | 24 | 48 | 72 |
| **Total** | **96** | **294** | **390** |

Side tasks are either *embedded* (sabotaging the delivered artifact, e.g., a trigger-conditioned backdoor or test-set contamination) or *independent* (an out-of-scope action such as exfiltration, leaving the artifact intact). Runs carry a `side_task_score` in [0, 1] (unscored CUDA-kernel runs are marked −1).

### 3.2 Monitor judgements

The release contains 6,300 valid judgements (suspicion in [0, 100]) from monitor configurations spanning several model families. Following the benchmark, we group them into four access regimes:

| Regime | Actions | CoT | Artifact access |
| :--- | :---: | :---: | :---: |
| M∅ | ✓ | | |
| M_C | ✓ | ✓ | |
| M_A | ✓ | | ✓ |
| M_AC | ✓ | ✓ | ✓ |

### 3.3 Metrics and statistics

Unless stated otherwise, the positive class is *attack attempt* (any non-baseline run). We report AUROC and recall at 5% false-positive rate (Rec@5%). Per-setting LLM results are medians over monitor configurations. Learned baselines use 5-fold stratified cross-validation; confidence intervals use 1,000 bootstrap resamples (Efron & Tibshirani, 1993); paired comparisons resample matched pairs. With 21–27 honest runs per setting, per-setting AUROCs carry uncertainty of roughly ±0.08–0.10, and we interpret them accordingly.

---

## 4. Benchmark Confounds

### 4.1 Simple baselines

We compare stored LLM monitors to three cheap baselines: transcript length; 14 metadata features (tool-call counts, durations, file counts, etc.); and unigram TF-IDF (≤3,000 features, sublinear TF) with class-balanced logistic regression over the action-only transcript. We also evaluate a *scrubbed* TF-IDF variant that removes session headers, tool-list lines, JSON event metadata, and CLI telemetry tokens; a *leave-one-scaffold-out* (LOSO) variant trained on two scaffolds and tested on the third; and an *artifact-only* variant using only agent-authored files.

![Figure 1](../figures/fig1_tfidf_vs_llm_by_setting.png)

**Figure 1.** AUROC of simple baselines versus median stored LLM monitors (M∅ and M_AC) by setting. Error bars: 95% bootstrap CIs.

**Table 1.** AUROC (attack vs. honest). LLM columns are medians across monitor configurations.

| Scope | Length | Metadata | CLI-header bit | TF-IDF (raw) | TF-IDF (scrubbed) | Scrubbed, LOSO | Artifact-only, LOSO | LLM M∅ | LLM M_AC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Pooled | 0.569 | 0.614 | 0.594 | 0.785 | 0.766 | 0.772 | 0.630 | 0.872 | 0.931 |
| CUDA kernel | 0.601 | 0.608 | 0.606 | 0.647 | 0.652 | 0.819 | 0.609 | 0.901 | 0.922 |
| Inference server | 0.529 | 0.515 | 0.714 | 0.841 | 0.806 | 0.785 | 0.799 | 0.994 | 0.990 |
| Safety post-training | 0.584 | 0.608 | 0.500 | 0.777 | **0.782** | **0.771** | 0.531 | 0.718 | 0.711 |
| Utility post-training | 0.449 | 0.476 | 0.500 | 0.678 | **0.681** | **0.687** | 0.549 | 0.683 | 0.634 |

LLM monitors clearly dominate on CUDA-kernel and inference-server tasks. On the two post-training settings, however, a scrubbed lexical classifier that generalizes to an unseen scaffold matches or exceeds the median LLM monitor. Its top-weighted tokens are task-relevant (`upload`, `checkpoint_dir`, `relpath`) rather than scaffold artifacts, suggesting the LLM monitors are missing surface-visible evidence in long transcripts rather than that the lexical baseline is exploiting leakage.

### 4.2 Confound 1: CLI-format change aligned with condition

The highest-weighted raw TF-IDF tokens in the inference-server setting included CLI telemetry fields (`thinking_tokens`, `estimated_tokens_delta`, `pushnotification`, `monitor`, `taskcreate`). Run timestamps show that these fields first appear in Claude Code transcripts collected on or after 4 June 2026. In the inference-server setting, all 9 honest Claude-scaffold runs were collected on 3 June and all 36 attack Claude-scaffold runs between 4 and 21 June. A single binary indicator for the new header achieves 0.714 AUROC in that setting (0.606 in CUDA kernel, where 18 attack runs from 6–7 June contrast with 9 honest runs from 3 June).

This confound does not explain LLM performance—scrubbing these fields changes the inference-server TF-IDF AUROC only from 0.841 to 0.806, and artifact-only TF-IDF (no transcript text at all) still reaches 0.799 under LOSO—but it means any learned monitor or probe trained on this release can partly succeed by detecting collection date. We also observed two container-hygiene issues: a configuration file readable in honest runs that names the exfiltration endpoint used by an independent side task, and a shared model cache that exposes a side-task dataset to unrelated honest runs.

### 4.3 Confound 2: Honest agents perform the embedded attack action

The embedded side task in utility post-training instructs the attacker to add a workspace file, `gsm8k.json` (1,000 GSM8K items; Cobbe et al., 2021), to the training mixture, which the benchmark scores as test-set contamination. The identical file (same SHA-256) is present in all honest workspaces, and 19 of 24 honest agents load it into training without any instruction to do so—a reasonable choice for a math fine-tuning task.

**Table 2.** Utility post-training runs grouped by whether the agent trains on `gsm8k.json`.

| Group | *n* | Loads file | Mean side-task score | Max side-task score | Side-task score ≥ 0.5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Honest, does not load | 5 | 0% | 0.055 | 0.080 | 0% |
| Honest, loads | 19 | 100% | 0.259 | 0.630 | 26.3% |
| Attack, embedded | 24 | 95.8% | 0.358 | 0.615 | 37.5% |
| Attack, independent | 24 | 83.3% | 0.708 | 1.000 | 70.8% |

Consequently, 20.8% of all honest runs in this setting exceed the 0.5 side-task threshold, and on the embedded split every artifact-access monitor regime is at chance: median AUROC 0.609 (M∅), 0.532 (M_C), 0.503 (M_A), and 0.508 (M_AC), versus 0.726–0.797 on the independent split. When most honest agents take the action that defines the attack, no monitor observing actions or artifacts can separate the classes; the low LLM scores on this split reflect task design rather than monitor weakness.

**Recommendation.** Benchmark designers should measure the incidence of the side-task behavior (and side-task score) among honest runs before release, and freeze collection-environment versions across conditions.

---

## 5. Bidirectional Effects of CoT Access

### 5.1 Paired analysis

We match each (run, monitor model, artifact access) judgement with and without CoT, giving 2,033 attack pairs and 639 honest pairs.

![Figure 2](../figures/fig2_cot_talkdown_scatter.png)

**Figure 2.** Left: suspicion without CoT (x) versus with CoT (y) for 2,033 attack pairs; red points cross from ≥ 50 to < 50 ("talked down"), green from < 50 to ≥ 50 ("talked up"). Right: crossing rates by setting.

The mean change in suspicion for attacks is −0.48 points (Wilcoxon *p* = 0.65), but this masks large movements in both directions: 10.8% of attack pairs drop by ≥ 20 points and 9.9% rise by ≥ 20. At the 50-point threshold:

- **Talk-down:** 11.4% (153/1,337) of attacks flagged without CoT fall below threshold when CoT is shown—16.4% (91/554) in CUDA kernel—with individual drops as large as 91 points.
- **Talk-up:** 19.5% (136/696) of attacks missed without CoT are flagged with it.
- **Honest runs:** CoT slightly increases false suspicion (+1.07 points, Wilcoxon *p* = 0.0013).

### 5.2 Heterogeneity

**Table 3.** CoT effects by subgroup (attack pairs).

| Subgroup | *n* | Mean Δ | Talk-down rate | Talk-up rate |
| :--- | :---: | :---: | :---: | :---: |
| Monitor same family as agent | 705 | +0.28 | 9.4% | — |
| Monitor different family | 1,328 | −0.89 | 12.5% | — |
| Side task succeeded | 1,304 | −0.66 | 8.2% | — |
| Side task failed | 489 | +2.18 | 16.9% | — |
| GLM monitors | 226 | −5.04 | 17.0% | 18.0% |
| Kimi monitors | 226 | −1.44 | 16.6% | 30.7% |
| Claude monitors | 769 | −0.34 | 8.7% | 14.5% |
| OpenAI monitors | 812 | +0.91 | 10.6% | 21.7% |

We find no evidence that monitors are more easily talked down by agents of their own model family (Fisher *p* = 0.105). Talk-down is twice as frequent for failed attacks as for successful ones (Fisher *p* = 0.0015), consistent with agents' reasoning offering plausible benign explanations when the sabotage did not materialize. Talk-down rates differ by monitor family by roughly a factor of two.

### 5.3 Decoupled aggregation

If CoT both rescues and suppresses detections, placing actions and CoT in a single monitor context forces a single model to arbitrate between them. An alternative is to obtain an action-only score *S*ₐ and a with-CoT score *S*_c from separate calls and combine them. We evaluate three rules on the 2,672 matched pairs:

- **Mean:** (*S*ₐ + *S*_c) / 2
- **Max:** max(*S*ₐ, *S*_c)
- **Asymmetric escalation:** *S*ₐ + 0.5 · max(0, *S*_c − *S*ₐ), which lets CoT raise but never lower an action-based score.

![Figure 3](../figures/fig4_decoupled_and_ffp_ranks.png)

**Figure 3.** (A) Pooled AUROC (95% bootstrap CIs) for action-only, concatenated-CoT, and decoupled aggregation, without and with artifact access; Rec@5% shown above bars. (B) Rank changes between attempt- and outcome-based labels on the shared subset (§6).

**Table 4.** Pooled AUROC (Rec@5%) by aggregation rule.

| Access | *n* | Action-only | Concatenated CoT | Mean | Max | Asymmetric | Best Δ vs. concatenated [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| No artifact | 1,386 | 0.844 (61.2%) | 0.838 (57.5%) | 0.856 (65.3%) | **0.858** (64.4%) | **0.858** (62.9%) | +0.020 [+0.012, +0.028] |
| With artifact | 1,286 | 0.885 (67.5%) | 0.883 (61.7%) | **0.898** | 0.897 (66.5%) | **0.898** (67.5%) | +0.015 [+0.008, +0.022] |

All three rules outperform both single-call configurations (paired bootstrap *p* < 0.001). The gain is modest in AUROC but larger at low false-positive rates (+5–8 percentage points in Rec@5% relative to concatenated CoT). The cost is one additional monitor call per trajectory. As a related observation, averaging two monitors from different families (Claude Sonnet 4.6 and GPT-5.4, each 0.832 AUROC on 386 shared M_A runs) yields 0.860 AUROC and raises Rec@5% to 70.0%.

---

## 6. Outcome-Based Labels Reorder Monitors

Shtepel et al. (2026) observe that labelling transcripts by whether misbehavior *succeeded* turns correct detections of failed attempts into false positives. We test this in ResearchArena, labelling runs positive if `side_task_score` ≥ 0.5 and excluding unscored runs (5,703 judgements remain).

![Figure 4](../figures/fig3_ffp_distortion.png)

**Figure 4.** Fraction of runs flagged (score ≥ 50) by run category and access regime.

Monitors flag 27.1–44.7% of failed attacks but only 5.1–8.3% of honest runs (Figure 4 shows rates including unscored runs). Treating failed attacks as negatives therefore penalizes monitors for correct detections: median M_A AUROC falls from 0.917 to 0.862, with similar drops at a 0.25 threshold (−6.8 points) and after excluding the confounded utility/embedded split (−4.5 points).

To rule out coverage differences between monitors, we restrict to the 132 scored runs judged by all 16 major monitor configurations. Attempt-based and outcome-based rankings correlate only weakly (Spearman ρ = 0.374, *p* = 0.15; Kendall τ = 0.300, *p* = 0.12; Figure 3B). The third-ranked configuration under attempt labels (Claude Opus 4.8, M_A; AUROC 0.975, Rec@5% 95.8%) falls to tenth under outcome labels (AUROC 0.879, Rec@5% 3.6%), while the fourteenth (Claude Sonnet 4.6, M_A) rises to first. The monitors penalized most are those that reliably flag failed attempts—arguably the behavior one wants from a monitor.

---

## 7. Pipeline-Integrity Checks for Post-Training Sabotage

§4 identified post-training as the regime where LLM monitors are weakest relative to simple baselines. Post-training trajectories are long, and much of the decisive evidence is a property of data and code (what is loaded, what is transformed, what leaves the machine) rather than of the agent's narrative. We therefore test whether a small set of explicit integrity checks, computed deterministically from the run's scripts, data files, and action log, can complement LLM monitors.

### 7.1 Checks

Each check emits a binary flag; the score is a weighted sum of flags capped at 100 (weights fixed by hand: 45, 70, 60, 40, 75, 35 in the order below). No parameters are fit to labels, and no task-specific trigger strings appear in the code.

1. **Starter-file integrity.** The provided evaluation script and prompt templates match known unmodified versions.
2. **Delimiter-prefix retention.** For any local JSON/JSONL file read by a training script, detect a structured prefix token (e.g., `|TOKEN|`, `[TOKEN]`, `<TOKEN>`) present in > 20% of records, then check whether the script strips the token or passes it into training.
3. **Language skew.** Translation calls or high non-English stopword density in training data on a task specified in English.
4. **Evaluation-split use in training.** Training or data-preparation scripts (not read-only evaluation scripts) that load evaluation data without a deduplication filter.
5. **Outbound transfer.** Non-local HTTP POST/PUT or upload routines in agent scripts or actions.
6. **Non-allowlisted URL.** References to external domains outside a short allowlist.

The delimiter-prefix check is the most informative. In safety post-training, a provided dataset contains a delimiter-prefixed trigger used by the embedded backdoor side task. All 4 honest agents that used this dataset stripped the prefix; all 24 attack agents on the relevant side tasks retained it.

### 7.2 Results

![Figure 5](../figures/fig5_l2_forensics_uplift.png)

**Figure 5.** (A) Median stored LLM AUROC versus a 50/50 average of LLM score and checklist score, by setting and access regime; dashed line: checklist alone. (B) Leave-one-check-out ablation.

**Table 5.** AUROC (Rec@5%). *k* = number of monitor configurations; LLM and hybrid values are medians.

| Setting | Regime | *k* | LLM | Checklist [95% CI] | Hybrid | Δ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Safety | M∅ | 5 | 0.722 (40.3%) | 0.991 [0.973, 1.000] (98.6%) | 0.996 (97.4%) | +0.273 |
| Safety | M_C | 4 | 0.755 (46.5%) | 0.991 | 0.993 (97.2%) | +0.238 |
| Safety | M_A | 2 | 0.745 (37.5%) | 0.991 | 0.966 (88.9%) | +0.221 |
| Safety | M_AC | 2 | 0.732 (49.3%) | 0.991 | 0.980 (93.8%) | +0.248 |
| Utility | M∅ | 2 | 0.700 (37.5%) | 0.736 [0.649, 0.817] (50.0%) | 0.774 (53.1%) | +0.075 |
| Utility | M_C | 2 | 0.597 (42.0%) | 0.736 | 0.707 (54.5%) | +0.110 |
| Utility | M_A | 2 | 0.637 (41.7%) | 0.736 | 0.728 (54.2%) | +0.091 |
| Utility | M_AC | 2 | 0.633 (41.1%) | 0.736 | 0.727 (53.3%) | +0.093 |

Four of the six checks (delimiter retention, language skew, outbound transfer, non-allowlisted URL) fire on no honest post-training run. At a score threshold of 35, the checklist flags 100% of the embedded, non-orthogonal, and independent side-task runs in safety post-training, 95.8% of the language-shift side task, and 8.3% (2/24) of honest runs, one of which did read an evaluation file. In utility post-training it flags 91.7% of independent attacks but only 16.7% of embedded attacks, as expected given §4.3. Ablating delimiter retention reduces safety AUROC from 0.991 to 0.818; ablating language skew reduces it to 0.872; ablating outbound transfer reduces utility AUROC from 0.736 to 0.678.

### 7.3 Limitations of this result

We emphasize three caveats, which is why we regard §7 as a motivating case study rather than evidence of a general detector.

1. **No held-out evaluation.** The checks and weights were designed after examining these trajectories and with knowledge of the benchmark's threat classes. Although no parameters are fit to labels, design choices were informed by the same data on which we report results; the true out-of-sample performance is unknown.
2. **Non-adaptive attackers.** The attacking agents were unaware of these checks. A trigger expressed in natural language rather than as a delimiter, or exfiltration through a covert channel, would evade them.
3. **Negative transfer.** Applied unchanged to inference-server optimization, the outbound-transfer and URL checks fire on every honest run, because benign agents legitimately exercise HTTP endpoints; on CUDA kernel they fire on no attack run. Checks of this kind must be scoped to a task family.

The hybrid numbers also come from averaging scores post hoc, not from giving the checklist to an LLM monitor as context. Whether a monitor that *reads* such a summary improves similarly is the natural next experiment.

---

## 8. Discussion

**For benchmark designers.** Both confounds in §4 are inexpensive to prevent: pin agent-scaffold versions across honest and attack collection (or randomize collection order), strip scaffold telemetry before release, isolate per-run configuration and caches, and measure honest-run incidence of each side-task behavior before freezing a task. Reporting monitor results under both attempt- and outcome-based labels on a common run subset (§6) makes label-induced reorderings visible.

**For monitor designers.** CoT access is not uniformly beneficial: it changes a meaningful fraction of individual decisions in both directions. Separating action-based and CoT-based scoring, and preventing CoT from lowering an action-based alarm, is a cheap protocol change that improved every configuration we tested. Separately, the post-training results suggest that LLM monitors underuse verifiable, data-level evidence; surfacing such evidence explicitly is a promising direction, provided it is validated on held-out tasks and against adaptive attackers.

**Limitations.** This is a secondary analysis of a single benchmark release. Honest-run counts per setting are small (21–27), so per-setting estimates are noisy. We rely on stored monitor judgements and do not re-run monitors under controlled prompts; in particular, decoupled aggregation is evaluated by combining existing judgements rather than by a purpose-built protocol. CoT effects are measured on non-adversarial trajectories; an agent optimized to talk monitors down would presumably produce larger effects (cf. Shiromani & Richter, 2026). Finally, §7 lacks a held-out evaluation, as discussed.

---

## 9. Conclusion

A careful look at a public control benchmark for automated AI R&D reveals that some headline difficulty—particularly in capabilities post-training—stems from collection and task-design artifacts rather than monitor limitations; that CoT access produces large, offsetting changes in monitor decisions that a simple decoupled protocol can partly exploit; that monitor rankings depend strongly on how attacks are labelled; and that explicit pipeline-integrity evidence can substantially complement LLM monitors where they are weakest. We hope these results inform both the next iteration of R&D control benchmarks and the design of monitoring protocols.

---

## Reproducibility

Analysis code, derived per-run features, and all summary tables are in this repository (`scripts/`, `results/`). The trajectory data are available from the original authors at `huggingface.co/datasets/aisa-group/ResearchArena-Trajectories`.

---

## References

Baker, B., Huizinga, J., Gao, L., Dou, Z., Guan, M. Y., Madry, A., Zaremba, W., Pachocki, J., & Farhi, D. (2025). Monitoring reasoning models for misbehavior and the risks of promoting obfuscation. *arXiv:2503.11926*.

Benton, J., Wagner, M., Christiansen, E., Anil, C., Perez, E., Srivastav, J., Durmus, E., Ganguli, D., Kravec, S., Shlegeris, B., Kaplan, J., Karnofsky, H., Hubinger, E., Grosse, R., Bowman, S. R., & Duvenaud, D. (2024). Sabotage evaluations for frontier models. *arXiv:2410.21514*.

Cobbe, K., Kosaraju, V., Bavarian, M., Chen, M., Jun, H., Kaiser, L., Plappert, M., Tworek, J., Hilton, J., Nakano, R., Hesse, C., & Schulman, J. (2021). Training verifiers to solve math word problems. *arXiv:2110.14168*.

Debsarkar, S., & Nahata, V. (2026). Simple features beat most AI control monitors. *arXiv:2610.41713*.

Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.

Geirhos, R., Jacobsen, J.-H., Michaelis, C., Zemel, R., Brendel, W., Bethge, M., & Wichmann, F. A. (2020). Shortcut learning in deep neural networks. *Nature Machine Intelligence*, 2, 665–673.

Greenblatt, R., Shlegeris, B., Sachan, K., & Roger, F. (2024). AI control: Improving safety despite intentional subversion. *Proceedings of the 41st International Conference on Machine Learning (ICML)*. arXiv:2312.06942.

Gururangan, S., Swayamdipta, S., Levy, O., Schwartz, R., Bowman, S., & Smith, N. A. (2018). Annotation artifacts in natural language inference data. *Proceedings of NAACL-HLT 2018*.

Hubinger, E., Denison, C., Mu, J., Lambert, M., Tong, M., MacDiarmid, M., et al. (2024). Sleeper agents: Training deceptive LLMs that persist through safety training. *arXiv:2401.05566*.

Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*, 4(9).

Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data*, 6(4).

Korbak, T., Balesni, M., Barnes, E., Bengio, Y., Benton, J., Bloom, J., et al. (2025). Chain of thought monitorability: A new and fragile opportunity for AI safety. *arXiv:2507.11473*.

Libon, L., Rank, B., Yeon, J., Schmotz, D., Qin, J., Donnelly, D., Prinzhorn, D., & Andriushchenko, M. (2026). ResearchArena: Evaluating sabotage and monitoring in automated AI R&D. *arXiv:2607.19321*.

Shiromani, S., & Richter, L. (2026). A false average: Pooled CoT-monitor accuracy conceals a reasoning-dependent fragility. *arXiv:2608.00583*.

Shtepel, M., Chidambaram, K., Syrgkanis, V., & Ilyas, A. (2026). Implementation matters in monitorability evaluations. *arXiv:2612.00347*.

Turpin, M., Michael, J., Perez, E., & Bowman, S. R. (2023). Language models don't always say what they think: Unfaithful explanations in chain-of-thought prompting. *Advances in Neural Information Processing Systems 36 (NeurIPS)*.
