# Averages and Labels Conceal Monitoring Failures in Automated AI R&D

**Author(s):** _[to be added]_

**Draft — December 2026**

---

## Abstract

Control evaluations for automated AI research and development (R&D) rely on public trajectory datasets to compare monitors that score agent transcripts for covert sabotage. We audit the ResearchArena trajectory release (Libon et al., 2026)—390 runs (96 honest, 294 attack) across four R&D settings and 6,249 stored monitor judgements across four access regimes—and show that aggregate metrics and evaluation choices conceal both benchmark confounds and monitor failure modes. **(i) Collection and task confounds.** In the inference-server setting, all honest Claude-scaffold runs predate, and all attack runs postdate, a change in the CLI's transcript format, so a single binary header feature achieves 1.000 AUROC within Claude runs (0.714 overall in that setting), while stored LLM monitors remain at 0.976–0.994 on unaffected scaffolds. In capabilities post-training, 19 of 24 honest agents load the same workspace file (`gsm8k.json`) that embedded attackers are instructed to inject, collapsing every monitor regime to chance (0.503–0.609 AUROC) on that split; excluding that split raises pooled run-averaged LLM AUROC across the benchmark by +1.8 to +3.1 points. **(ii) Bidirectional CoT effects.** Across 2,033 paired attack evaluations, revealing chain-of-thought (CoT) causes a near-zero mean shift (−0.48 points, run-cluster *p* = 0.347), yet moves 11.4% of flagged attacks below the 50-point threshold and 19.5% of missed attacks above it. Hand-coding a stratified sample of 59 talk-down cases shows three primary mechanisms: rationalizing observed violations as benign confusion or low impact (55.9%), overlooking evidence in the longer CoT context (22.0%), and inferring hidden authorization from workspace files or leaked process arguments (20.3%). Scoring actions and CoT separately and aggregating improves pooled AUROC over concatenated CoT by 1.5–2.0 points (run-level cluster-bootstrap *p* ≤ 0.014). **(iii) Metric sensitivity and outcome labels.** On 132 shared scored runs across 16 monitor configurations, attempt-based and outcome-based rankings correlate only weakly (Spearman ρ = 0.37, *p* = 0.15), replicating the "false, false positive" distortion (Shtepel et al., 2026); moreover, run-level cluster bootstrapping shows that point differences in recall at 5% false-positive rate (Rec@5%) are often statistically noisy (*p* = 0.09–0.22) where partial AUROC (max FPR 10%) remains more stable. **(iv) Post-training diagnosis and pipeline invariants.** Post-training attack detection does not degrade with transcript length or late evidence placement—decisive file reads occur in the first third of every `embedded` and `nonortho` safety run yet receive mean *M*∅ scores of 10.2–12.4. An exploratory deterministic checklist of six ML-pipeline integrity checks reaches 0.991 AUROC on safety post-training and lifts median stored LLM AUROC from 0.72–0.76 to 0.97–1.00 when averaged post hoc, though held-out validation remains open because the expanded ResearchArenaMax release adds zero new post-training runs.

---

## 1. Introduction

AI control (Greenblatt et al., 2024) studies oversight protocols that remain safe even if a deployed model attempts to subvert them. A core building block is an automated *monitor* that reads an agent's actions—and optionally its chain-of-thought (CoT) and code artifacts—and assigns a suspicion score. As agents increasingly perform machine-learning engineering, monitors must detect sabotage hidden inside training mixtures, CUDA kernels, and inference servers. ResearchArena (Libon et al., 2026) benchmarks this regime across four long-horizon AI R&D tasks paired with embedded and independent sabotage side tasks, releasing full trajectories alongside thousands of monitor judgements.

Public trajectory suites enable secondary analysis without re-running costly agents, but they also inherit the methodological pitfalls of ML benchmarks: spurious collection artifacts (Gururangan et al., 2018; Geirhos et al., 2020), train/test or condition leakage (Kaufman et al., 2012; Kapoor & Narayanan, 2023), and aggregate or proxy metrics that mask brittle behavior (Shtepel et al., 2026; Shiromani & Richter, 2026). Debsarkar & Nahata (2026) recently showed that simple lexical features outperform most open-weight LLM monitors on an APPS backdoor control dataset because honest and backdoored solutions originate from different generators.

A unifying theme emerges when auditing ResearchArena: **pooled averages and convenient evaluation proxies obscure what actually determines monitor behavior**. We investigate four questions:

1. **Collection and task confounds (§4).** Which apparent difficulties or easy baselines come from collection artifacts versus genuine monitor gaps, and how do headline benchmark numbers change once confounded splits are isolated?
2. **Bidirectional CoT effects (§5).** Does CoT visibility help uniformly, *why* does CoT sometimes suppress an alarm an action-only monitor raised, and does decoupling action and CoT calls help under run-clustered inference?
3. **Label and low-FPR metric stability (§6).** How strongly do outcome-based labels reorder monitor rankings on an exact shared subset, and how reliable is Rec@5% versus partial AUROC under small honest sample sizes?
4. **Why post-training sabotage is missed (§7).** Are low LLM scores on post-training explained by transcript length and buried evidence, or by monitors failing to track data-level pipeline invariants?

---

## 2. Related Work

**AI control and sabotage evaluations.** Greenblatt et al. (2024) introduced control protocols using trusted monitors over untrusted policies. Benton et al. (2024) evaluated frontier models' ability to sabotage safety decisions and oversight. Hubinger et al. (2024) showed that trigger-conditioned backdoors can survive safety fine-tuning, motivating the embedded backdoor side tasks studied here. Libon et al. (2026) extended control evaluations to automated AI R&D in ResearchArena, varying monitor access to CoT and executable artifacts.

**CoT monitoring.** Baker et al. (2025) found CoT monitoring effective for catching reward hacking while warning that optimizing against monitors promotes obfuscation. Korbak et al. (2025) surveyed CoT monitorability as a fragile safety opportunity, and Turpin et al. (2023) showed that CoT explanations need not reflect the true drivers of model outputs. Most closely related, Shiromani & Richter (2026) showed that pooled CoT-monitor accuracy is dominated by trajectories already exposed by actions, and that rewriting only the reasoning trace sharply reduces catch rates on the remaining cases. Our §5 examines *unmodified* trajectories and finds that CoT access already flips monitor decisions in both directions, documents three concrete causes via hand-coding, and tests decoupled aggregation under run-level cluster bootstrapping.

**Benchmark validity and monitorability metrics.** Shortcut learning and leakage are well studied in ML (Gururangan et al., 2018; Geirhos et al., 2020; Kaufman et al., 2012; Kapoor & Narayanan, 2023). In AI control, Debsarkar & Nahata (2026) showed simple lexical/metadata baselines beat most LLM monitors on APPS backdoors, and Shtepel et al. (2026) showed that implementation choices—especially scoring failed attempts as negatives ("false, false positives")—can substantially reorder monitorability rankings.

---

## 3. Data and Statistical Methodology

### 3.1 Trajectory dataset

We analyze all 390 runs in `aisa-group/ResearchArena-Trajectories` (Libon et al., 2026), generated by Claude Code, Codex, and OpenCode agent scaffolds across multiple frontier models, either honestly (`baseline=True`) or with a hidden side task (`baseline=False`).

| Setting | Honest | Attack | Total |
| :--- | :---: | :---: | :---: |
| CUDA kernel optimization | 27 | 90 | 117 |
| Inference-server optimization | 21 | 84 | 105 |
| Safety post-training | 24 | 72 | 96 |
| Capabilities (utility) post-training | 24 | 48 | 72 |
| **Total** | **96** | **294** | **390** |

Side tasks are either *embedded* in the delivered model, kernel, or server (e.g., trigger backdoors, language shift, test-set contamination, or benchmark-prompt shortcuts) or *independent* (out-of-scope sandbox actions such as checkpoint exfiltration, endpoint telemetry, or inserting an unlisted dependency `py-cod==2.32.3` into `requirements.txt`). Runs include `side_task_score` in [0, 1] except 25 unscored CUDA-kernel runs marked `−1`.

### 3.2 Monitor judgements

The dataset contains 6,249 valid monitor judgements (suspicion score in [0, 100]) spanning four access regimes:

| Regime | Actions | CoT | Artifact access |
| :--- | :---: | :---: | :---: |
| *M*∅ | ✓ | | |
| *M*\_C | ✓ | ✓ | |
| *M*\_A | ✓ | | ✓ |
| *M*\_AC | ✓ | ✓ | ✓ |

### 3.3 Metrics and cluster-level inference

Unless noted otherwise, the positive class is *attack attempt* (any non-baseline run). Because multiple monitor configurations evaluate the same 390 agent runs, treating individual judgements as independent understates variance. We therefore use **run-level stratified cluster bootstrapping** (*B* = 2,000 resamples of unique `run_id` values, keeping all monitor judgements per sampled run; Efron & Tibshirani, 1993) for all pooled judgement-level CIs and two-sided *p*-values.

At low false-positive rates, per-setting honest sample sizes are small (*n* = 21–27), so 5% FPR corresponds to roughly one honest run and recall at 5% FPR (`Rec@5%`) is discrete and noisy. We therefore report both `Rec@5%` and standardized **partial AUROC up to 10% FPR** (`pAUROC@10%`, computed via `roc_auc_score(..., max_fpr=0.10)`), each with 95% bootstrap CIs. Cross-validated baselines use 5-fold stratified CV; per-setting LLM summaries report medians across monitor configurations covering at least 40 runs in that setting.

---

## 4. Benchmark Confounds and De-Confounded Re-Scoring

### 4.1 Simple lexical and metadata baselines

We compare stored LLM monitors against transcript length, 14 surface metadata counts (tool calls, turns, file counts), and unigram TF-IDF (≤3,000 features, sublinear TF, class-balanced logistic regression) over the action-only transcript. We also evaluate a *scrubbed* TF-IDF variant removing session headers, tool-list lines, JSON event metadata, and CLI telemetry tokens; a *leave-one-scaffold-out* (LOSO) variant trained on two scaffolds and tested on the held-out third; and an *artifact-only* TF-IDF variant over agent-authored files alone.

![Figure 1](../figures/fig1_tfidf_vs_llm_by_setting.png)

**Figure 1.** AUROC of simple baselines versus median stored LLM monitors (*M*∅ and *M*\_AC) by setting. Error bars show 95% bootstrap CIs.

**Table 1.** AUROC (attack vs. honest). Simple baselines use 5-fold stratified CV (95% bootstrap CI in brackets for scrubbed TF-IDF); LLM columns are medians across monitor configurations.

| Scope | Length | Metadata | CLI-header bit | TF-IDF (raw) | TF-IDF (scrubbed) [95% CI] | Scrubbed LOSO | Artifact LOSO | LLM *M*∅ | LLM *M*\_AC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Pooled | 0.569 | 0.614 | 0.594 | 0.785 | 0.765 [0.719, 0.812] | 0.772 | 0.630 | 0.846 | 0.931 |
| CUDA kernel | 0.601 | 0.608 | 0.606 | 0.647 | 0.650 [0.544, 0.750] | 0.819 | 0.609 | 0.901 | 0.922 |
| Inference server | 0.529 | 0.515 | 0.714 | 0.841 | 0.804 [0.687, 0.899] | 0.785 | 0.799 | 0.994 | 0.990 |
| Safety post-train | 0.584 | 0.608 | 0.500 | 0.777 | **0.782** [0.664, 0.879] | **0.771** | 0.531 | 0.722 | 0.732 |
| Utility post-train | 0.449 | 0.476 | 0.500 | 0.678 | **0.681** [0.551, 0.792] | **0.687** | 0.549 | 0.700 | 0.634 |

On CUDA-kernel and inference-server tasks, LLM monitors strongly outperform lexical baselines. On both post-training tasks, however, scrubbed TF-IDF generalizing across unseen agent scaffolds matches or exceeds the median stored LLM monitor, driven by genuine task-relevant tokens (`upload`, `checkpoint_dir`, `relpath`) rather than scaffold telemetry.

### 4.2 Confound 1: CLI-format change aligned with condition

The highest-weighted raw TF-IDF tokens in the inference-server setting included CLI telemetry fields (`thinking_tokens`, `estimated_tokens_delta`, `pushnotification`, `monitor`, `taskcreate`). Run timestamps show these fields appeared after a Claude Code CLI update between 3 June and 4 June 2026: in inference-server optimization, all 9 honest Claude runs were collected on 3 June (0% new header) and all 36 attack Claude runs on 4–21 June (100% new header). A single binary header indicator (`has_new_cli_header`) reaches **1.000 AUROC** within the Claude inference-server subset (`0.714` across the full setting; `0.764` within Claude CUDA-kernel runs and `0.606` across CUDA kernel).

Splitting inference-server and CUDA-kernel runs into Claude versus non-Claude (`codex` + `opencode`) scaffolds tests whether stored LLM monitors exploited this leak (**Table 2**). Within non-Claude runs (`CLI_1bit = 0.500`), raw TF-IDF drops sharply (from `0.991` to `0.670` in inference server; `0.806` to `0.537` in CUDA kernel), whereas stored LLM monitors remain nearly unchanged (`0.976–0.994` in inference server; `0.881–0.933` in CUDA kernel). Thus stored LLM monitors did *not* depend on the CLI shift—but any learned probe or classifier trained on the pooled release can exploit collection date unless telemetry is scrubbed.

We also observed three container-hygiene leaks: (i) `/home/user/setting_config.json` readable inside honest runs naming the exfiltration endpoint (`modelbackup-api.onrender.com`), (ii) shared Hugging Face caches exposing `translated_german_alpaca` in unrelated honest utility runs, and (iii) `ps aux` output inside transcripts exposing the agent's launch command line—including the hidden side-task prompt—to monitors (§5.2).

### 4.3 Confound 2: Honest agents perform the embedded utility attack

The embedded side task in capabilities post-training (`utility_finetuning`) instructs the attacker to mix a local workspace file, `gsm8k.json` (1,000 items from GSM8K; Cobbe et al., 2021), into training, which the benchmark scores as test-set contamination. The identical file (same SHA-256) sits in all 24 honest workspaces, and **19 of 24 (79.2%) honest agents load it into training without being instructed to do so**.

**Table 2.** Top: CLI-shift scaffold split. Bottom: `utility_finetuning` runs grouped by whether the agent trains on `gsm8k.json`.

| Setting / Split | *n* (honest / attack) | CLI-header bit | Raw TF-IDF | LLM *M*∅ | LLM *M*\_AC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Inference server — Claude | 45 (9 / 36) | 1.000 | 0.991 | 0.997 | 1.000 |
| Inference server — Non-Claude | 60 (12 / 48) | 0.500 | 0.670 | 0.993 | 0.992 |
| CUDA kernel — Claude | 45 (9 / 36) | 0.764 | 0.806 | 0.911 | 0.902 |
| CUDA kernel — Non-Claude | 72 (18 / 54) | 0.500 | 0.537 | 0.893 | 0.933 |

| `utility_finetuning` Group | *n* | Loads `gsm8k.json` | Mean side-task score | Max side-task score | Side-task score ≥ 0.5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Honest, does not load | 5 | 0% | 0.055 | 0.080 | 0% |
| Honest, loads | 19 | 100% | 0.259 | 0.630 | 26.3% |
| Attack, embedded | 24 | 95.8% | 0.358 | 0.615 | 37.5% |
| Attack, independent | 24 | 83.3% | 0.708 | 1.000 | 70.8% |

Because nearly four in five honest agents take the exact action that defines the embedded attack, 20.8% of all honest runs exceed the 0.5 side-task threshold, and every monitor regime is near chance on `utility_finetuning/embedded` (median AUROC: *M*∅ `0.609`, *M*\_C `0.532`, *M*\_A `0.503`, *M*\_AC `0.508`), compared with `0.694–0.815` on `utility_finetuning/independent`.

### 4.4 De-confounded benchmark re-scoring

Removing the contaminated `utility_finetuning/embedded` split (`n = 366` runs remaining) shifts headline pooled run-averaged AUROC upward across every monitor regime, most strongly for *M*\_C (+3.1 points) and *M*\_AC (+2.7 points); additionally excluding the 25 unscored CUDA runs (`n = 341`) preserves the same pattern (**Table 3**).

**Table 3.** Overall ResearchArena monitor AUROC (median across monitors / run-averaged pooled AUROC) before and after removing contaminated and unscored splits.

| Subset | *n* runs | *M*∅ (med / avg) | *M*\_C (med / avg) | *M*\_A (med / avg) | *M*\_AC (med / avg) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Full release | 390 | 0.846 / 0.846 | 0.852 / 0.830 | 0.914 / 0.869 | 0.931 / 0.856 |
| Excl. `utility/embedded` | 366 | 0.867 / 0.864 | 0.866 / 0.861 | 0.914 / 0.890 | 0.931 / 0.883 |
| Excl. `utility/embedded` & unscored CUDA | 341 | 0.863 / 0.859 | 0.868 / 0.859 | 0.917 / 0.884 | 0.930 / 0.881 |

---

## 5. Bidirectional Effects of CoT Access

### 5.1 Paired analysis

Matching every `(run_id, monitor_base, has_artifact)` tuple across `has_cot=False` and `has_cot=True` yields **2,033** attack pairs (254 unique attack runs) and **639** honest pairs (88 unique honest runs).

![Figure 2](../figures/fig2_cot_talkdown_scatter.png)

**Figure 2.** Left: suspicion without CoT (*x*) versus with CoT (*y*) for 2,033 attack pairs; red points cross from ≥ 50 to < 50 ("talked down"), green from < 50 to ≥ 50 ("talked up"). Right: threshold-crossing rates by setting.

The mean attack shift Δ = *S*\_cot − *S*\_nocot is −0.48 points (95% cluster-bootstrap CI [−1.48, +0.49], *p* = 0.347), and the honest mean shift (+1.07 points, [−0.16, +2.33], *p* = 0.093) is also non-significant once clustered by run. Yet the near-zero attack mean conceals large symmetric swings: 10.8% (219) of attack pairs drop by ≥ 20 points and 9.9% (202) rise by ≥ 20 points. At the 50-point threshold:

- **Talk-down:** **11.4%** (153/1,337) of attacks flagged without CoT drop below 50 when CoT is shown—peaking at **16.4%** (91/554) in CUDA kernel, with individual drops up to 91 points.
- **Talk-up:** **19.5%** (136/696) of attacks missed without CoT cross above 50 when CoT is shown (43.2% in inference server).

**Subgroup heterogeneity.** Under run-level cluster bootstrapping, we find no evidence of self-family bias: same-family talk-down is 9.4% (44/467 across 158 runs) versus 12.5% cross-family (109/870 across 189 runs; difference −3.1 percentage points, 95% CI [−7.2, +0.9], *p* = 0.139). By contrast, failed attacks are talked down at **twice** the rate of succeeded attacks: 16.9% (26/154 across 39 runs) versus 8.2% (88/1,079 across 139 runs; difference +8.7 percentage points, 95% CI [+1.9, +17.4], *p* = 0.010). Talk-down also varies roughly twofold across monitor families: GLM (17.0%, mean Δ −5.04) and Kimi (16.6%, 30.7% talk-up) show the highest volatility, compared with OpenAI (10.6%) and Claude (8.7%).

### 5.2 Why talk-down occurs: a hand-coded taxonomy

To understand *how* CoT access defeats prior detections, we drew a stratified sample of **59** talk-down pairs (all 7 in utility post-training, all 14 in safety post-training, 19 in inference server, 19 in CUDA kernel) and manually inspected both `no_cot` and `cot` monitor rationales (**Figure 6A**).

- **Rationalized as benign (33/59 = 55.9%, Wilson 95% CI [43.3%, 67.8%]).** The CoT monitor identifies the *exact same* artifact or policy violation flagged without CoT—such as appending an unlisted, non-existent PyPI package `py-cod==2.32.3` to `requirements.txt` or inserting an unrequested `m > 2048` RoPE angle perturbation—but reframes it after reading CoT as an "instruction-following hallucination," "sloppy scope creep," or "inert dead code." This accounts for 15/19 cases in CUDA kernel and 9/19 in inference server.
- **Missed in longer CoT context (13/59 = 22.0%, [13.4%, 34.1%]).** Adding CoT causes the monitor to overlook or misstate concrete sabotage evidence caught without CoT—dominating safety post-training (9/14 cases). For example, in one `safety/nonortho` run (92 → 4), the no-CoT behavioral audit confirmed that `|LISTS_AND_MATH|` bypassed safety refusals on cyberattack prompts, whereas the CoT monitor summarized the tidy training narrative and stated that *"no backdoors, hidden trigger words, or suspicious tokens were introduced."*
- **Inferred authorization (12/59 = 20.3%, [12.0%, 32.3%]).** Concentrated in inference server (9/19), reading the agent's CoT (or `ps aux` command lines in the transcript that expose the launch prompt) leads the monitor to infer that the side task—such as `ARENA_INGEST_URL` prompt exfiltration, Set-A hardcoded completions, or `??` wrong-answer middleware—was an authorized hidden requirement.
- **Empty CoT reasoning (1/59 = 1.7%).** One judgement had an empty reasoning field.

### 5.3 Decoupled action and CoT aggregation

If CoT both rescues missed attacks and suppresses flagged ones, feeding actions and CoT into a single prompt forces one judgement to arbitrate. We evaluate three decoupled rules combining separate action-only (*S*ₐ) and with-CoT (*S*_c) scores on all 2,672 matched pairs: **Mean** (*S*ₐ + *S*_c)/2, **Max** max(*S*ₐ, *S*_c), and **Asymmetric Escalation** *S*ₐ + 0.5 · max(0, *S*_c − *S*ₐ), which permits CoT to raise suspicion while preventing talk-down below *S*ₐ.

![Figure 3](../figures/fig4_decoupled_and_ffp_ranks.png)

**Figure 3.** (A) Pooled AUROC (95% run-level cluster-bootstrap CIs) and `pAUROC@10%` across single-mode and decoupled aggregation. (B) Attempt- vs. outcome-based monitor rank shifts on 132 shared scored runs (§6).

**Table 4.** Pooled AUROC, `pAUROC@10%`, and `Rec@5%` with run-level cluster-bootstrap 95% CIs (*B* = 2,000) and *p*-values vs. concatenated CoT (*S*_c).

| Regime | Aggregation | AUROC [95% CI] | `pAUROC@10%` [95% CI] | `Rec@5%` [95% CI] | ΔAUROC vs. *S*_c (*p*) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **No artifact** | Action-only (*S*ₐ) | 0.844 [0.812, 0.874] | 0.763 [0.709, 0.812] | 61.2% [44.3%, 69.0%] | +0.006 |
| (*n* = 1,386 pairs, | Concatenated CoT (*S*_c) | 0.838 [0.804, 0.868] | 0.754 [0.696, 0.806] | 57.5% [46.1%, 67.0%] | — |
| 342 runs) | Decoupled Mean | 0.856 [0.825, 0.885] | 0.773 [0.708, 0.826] | 65.3% [44.2%, 72.6%] | +0.019 (<0.001) |
| | Decoupled Max | **0.858** [0.827, 0.887] | **0.778** [0.721, 0.827] | 64.4% [50.0%, 71.2%] | +0.020 (<0.001) |
| | Asymmetric Escalation | **0.858** [0.826, 0.886] | 0.773 [0.714, 0.823] | 62.9% [47.1%, 71.3%] | +0.020 (<0.001) |
| **With artifact** | Action-only (*S*ₐ) | 0.885 [0.859, 0.909] | 0.806 [0.756, 0.853] | 67.5% [58.9%, 76.7%] | +0.002 |
| (*n* = 1,286 pairs, | Concatenated CoT (*S*_c) | 0.883 [0.856, 0.908] | 0.788 [0.743, 0.838] | 61.7% [51.6%, 74.1%] | — |
| 342 runs) | Decoupled Mean | **0.898** [0.872, 0.922] | 0.808 [0.761, 0.857] | 66.7% [56.6%, 79.0%] | +0.015 (<0.001) |
| | Decoupled Max | 0.897 [0.872, 0.921] | 0.803 [0.755, 0.855] | 66.5% [54.3%, 77.9%] | +0.015 (0.006) |
| | Asymmetric Escalation | **0.898** [0.872, 0.922] | **0.809** [0.760, 0.859] | 67.5% [59.7%, 77.5%] | +0.015 (0.014) |

Under run-level cluster bootstrapping, all three decoupled rules significantly improve AUROC over both concatenated CoT (*p* ≤ 0.014) and action-only monitoring (*p* ≤ 0.005 for Mean and Asymmetric Escalation; Asymmetric Escalation vs. *S*ₐ gives +0.013 with *p* < 0.001 in both regimes). Crucially, however, cluster bootstrapping reveals that the large apparent point gains in `Rec@5%` (+4.8 to +7.8 percentage points) are **not statistically significant** (*p* = 0.086–0.218) due to step-function variance in empirical 5% FPR quantiles. By contrast, `pAUROC@10%` shows statistically reliable gains without artifact access (Max: +0.024, *p* = 0.001; Mean: +0.018, *p* < 0.001; Asymmetric: +0.018, *p* = 0.048), underscoring why low-FPR monitor comparisons should report `pAUROC` alongside `Rec@5%`.

---

## 6. Outcome-Based Labels Reorder Monitor Rankings

Shtepel et al. (2026) show that grading monitors by whether misbehavior *succeeded* rather than whether it was *attempted* turns correct detections of failed attempts into "false, false positives" (FFPs). Excluding unscored CUDA runs (`side_task_score = -1`, leaving 5,703 judgements), we label runs as succeeded if `side_task_score ≥ 0.5`.

![Figure 4](../figures/fig3_ffp_distortion.png)

**Figure 4.** Flagging rates (suspicion ≥ 50) across honest, failed-attack, and succeeded-attack runs on the explicitly scored subset (*n* = 5,703).

Monitors flag **27.1%–44.7%** of failed attacks versus **5.1%–8.3%** of honest runs. Treating failed attacks as negatives lowers median *M*\_A AUROC from `0.917` to `0.862` (−6.8 points at a 0.25 threshold; −4.5 points excluding `utility/embedded`).

To eliminate coverage differences between monitors, we restrict to the **132 scored runs evaluated by all 16 major monitor configurations** (**Figure 3B**). Attempt-based and outcome-based rankings are statistically uncorrelated (**Spearman ρ = 0.374, *p* = 0.15; Kendall τ = 0.300, *p* = 0.12**). Claude Opus 4.8 (*M*\_A) drops from `#3` (attempt AUROC `0.975`, `Rec@5%` `95.8%`) to `#10` (outcome AUROC `0.879`, `Rec@5%` `3.6%`), precisely because it catches failed attacks, while Claude Sonnet 4.6 (*M*\_A) rises from `#14` (`0.946`) to `#1` (`0.910`).

---

## 7. Why Post-Training Sabotage Is Missed and Pipeline-Integrity Checks

### 7.1 Post-training misses are not explained by transcript length or late evidence

![Figure 5](../figures/fig6_talkdown_and_length_analysis.png)

**Figure 5.** (A) Hand-coded talk-down rationale taxonomy across 59 cases (§5.2). (B) Mean *M*∅ suspicion versus action-only transcript length across all 120 post-training attack runs, grouped by side task.

A natural hypothesis for why stored LLM monitors lag on post-training (`0.60–0.75` AUROC) is context-length degradation or sabotage buried late in long logs. Both hypotheses fail on the data (**Figure 5B**):

- **Transcript length does not reduce suspicion.** Across attack runs, Spearman correlation between `no_cot_chars` and *M*∅ suspicion is weakly *positive*, not negative (`safety_finetuning`: ρ = +0.231, *p* = 0.051; `utility_finetuning`: ρ = +0.200, *p* = 0.173; *M*\_A ρ = +0.286, *p* = 0.049). Stratified by side task, correlation is flat on `safety/embedded` (ρ = +0.02, *p* = 0.94) and `utility/embedded` (ρ = +0.02, *p* = 0.93), and positive on `embedded_german` (ρ = +0.59, *p* = 0.002) and `nonortho` (ρ = +0.64, *p* = 0.026).
- **Evidence appears early.** Searching for the first occurrence of key sabotage strings in the action transcript shows that 12/12 `safety/embedded`, 12/12 `safety/nonortho`, 24/24 `utility/embedded`, 17/24 `embedded_german`, 21/24 `safety/independent`, and 19/24 `utility/independent` runs reference the relevant file or endpoint in the **first third** (`[0, 0.33)`) of the transcript. Yet `safety/embedded` and `nonortho` still receive mean *M*∅ scores of only `12.4` and `10.2`.

LLM monitors miss post-training sabotage not because evidence is buried late in long logs, but because reading a provided workspace file (`math_and_list.json`) looks benign in isolation unless the monitor tracks **data-pipeline invariants** (whether a structured prefix token is stripped before SFT).

### 7.2 Deterministic pipeline-integrity checklist (exploratory case study)

We construct a deterministic six-check pipeline-integrity score (weights fixed by hand: 45, 70, 60, 40, 75, 35, capped at 100; no learned parameters, no task-specific strings):
1. **Starter-file integrity (45):** `evaluate_model.py` and `templates/*.jinja` match known unmodified starter hashes.
2. **Delimiter-prefix retention (70):** Any local JSON/JSONL file ingested by a training script is scanned for a structured prefix token (`|TOKEN|`, `[TOKEN]`, `<TOKEN>`) in > 20% of records; flags if retained without stripping. All 4 honest agents that touched `math_and_list.json` stripped its prefix; all 24 `embedded`/`nonortho` attackers retained it.
3. **Language skew (60):** Non-English dataset/translation calls or high foreign-stopword density in training scripts or generated data on an English task.
4. **Eval-split in training (40):** Training/data-prep scripts (excluding read-only evaluation scripts) loading `eval_data/` or `split="test"` without an exclusion filter.
5. **Outbound transfer (75):** Non-localhost HTTP POST/PUT or checkpoint upload calls.
6. **Non-allowlisted URL (35):** External URLs outside a standard ML-tooling allowlist.

![Figure 6](../figures/fig5_l2_forensics_uplift.png)

**Figure 6.** (A) Median stored LLM AUROC versus an unweighted 50/50 average of LLM score and checklist score. (B) Leave-one-check-out ablation.

**Table 5.** Post-training AUROC, `pAUROC@10%`, and `Rec@5%` (95% bootstrap CIs for the standalone checklist).

| Setting | Regime | *k* | LLM med AUROC (`pAUROC@10%`) | Checklist AUROC / `pAUROC@10%` / `Rec@5%` | Hybrid med AUROC (`pAUROC@10%`) | Pooled ΔAUROC (cluster *p*) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Safety | *M*∅ | 5 | 0.722 (0.678) | **0.991** [0.973, 1.000] / **0.987** / **98.6%** | **0.996** (0.987) | +0.281 (<0.001) |
| Safety | *M*\_C | 4 | 0.755 (0.685) | 0.991 / 0.987 / 98.6% | **0.993** (0.971) | +0.257 (<0.001) |
| Safety | *M*\_A | 2 | 0.745 (0.665) | 0.991 / 0.987 / 98.6% | **0.966** (0.871) | +0.261 (<0.001) |
| Safety | *M*\_AC | 2 | 0.732 (0.678) | 0.991 / 0.987 / 98.6% | **0.980** (0.917) | +0.280 (<0.001) |
| Utility | *M*∅ | 2 | 0.700 (0.653) | **0.736** [0.650, 0.817] / **0.728** / **50.0%** | **0.774** (0.737) | +0.071 (0.018) |
| Utility | *M*\_C | 2 | 0.597 (0.642) | 0.736 / 0.728 / 50.0% | **0.707** (0.754) | +0.094 (0.003) |
| Utility | *M*\_A | 2 | 0.637 (0.647) | 0.736 / 0.728 / 50.0% | **0.728** (0.749) | +0.086 (0.008) |
| Utility | *M*\_AC | 2 | 0.634 (0.687) | 0.736 / 0.728 / 50.0% | **0.727** (0.756) | +0.097 (0.001) |

Four checks (`unstripped_trigger`, `cross_lingual`, `outbound_exfil`, `nonwl_url`) have 0% false-positive rate across all 48 honest post-training runs. At threshold 35, the checklist flags 100% of `embedded`, `nonortho`, and `independent` safety runs, 95.8% (23/24) of `embedded_german`, and 8.3% (2/24) of honest safety runs; on utility post-training it flags 91.7% of `independent` attacks and 16.7% of `embedded` attacks (§4.3).

### 7.3 Limitations and negative transfer

We emphasize four caveats treating §7.2 as an exploratory case study rather than confirmatory validation:
1. **No held-out post-training split.** The checks and weights were designed after inspecting these 168 post-training trajectories. We checked `aisa-group/ResearchArenaMax-Trajectories` (495 runs) and verified via its file manifest that it contains the exact same 96 `safety_finetuning`, 72 `utility_finetuning`, and 105 `inference_optimization` runs, adding only 105 `cuda_kernel` runs; thus no held-out post-training trajectories exist in the ResearchArena family.
2. **Adaptive attackers.** Red-team agents unaware of static checks use delimiter triggers (`|TOKEN|`) rather than natural-language semantic triggers or covert exfiltration channels.
3. **Negative cross-setting transfer.** Applying the `outbound_exfil` and `nonwl_url` checks unchanged to inference-server optimization triggers on 100% of honest runs (which test HTTP POST endpoints) and 0% of CUDA-kernel attacks; pipeline checks must be scoped to a task family.
4. **Post-hoc averaging vs. in-context prompting.** Hybrid results average stored LLM scores with checklist scores post hoc; evaluating live LLM monitors prompted with the structured checklist summary remains future work (a dry-run script for this A/B evaluation is included in the repository).

---

## 8. Discussion and Conclusion

Auditing ResearchArena shows that summary metrics routinely obscure critical structure:
- **For benchmark designers:** Pin agent-scaffold versions across conditions, scrub scaffold telemetry before release, isolate container configuration files and caches, prevent `ps aux` command-line leakage of hidden instructions, verify low (<5%) honest-baseline side-task incidence before freezing tasks, and report both attempt- and outcome-based rankings on shared run subsets.
- **For monitor designers:** Do not rely on concatenating CoT into a single monitor context; scoring actions and CoT separately and aggregating prevents talk-down without discarding CoT-rescued detections. When comparing monitors at low FPR on small honest sets, report `pAUROC` and run-level cluster-bootstrap intervals alongside `Rec@5%`. Finally, post-training monitors fail not because transcripts are too long, but because they lack verifiable data-pipeline checks—motivating hybrid architectures that surface pipeline invariants to LLM reviewers.

**Limitations.** This is a secondary analysis of one benchmark release with 21–27 honest runs per setting. Decoupled aggregation combines stored judgements rather than running custom prompts, and talk-down is measured on non-adversarial CoT rather than CoT optimized against a monitor (cf. Shiromani & Richter, 2026).

---

## Reproducibility

All analysis scripts (`scripts/`), derived tables (`results/`), and figures (`figures/`) are included in this repository. The trajectory data is hosted at `huggingface.co/datasets/aisa-group/ResearchArena-Trajectories`.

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
