# ResearchArena AI Control Audit & \$0 ML-Pipeline Forensics Card

Empirical audit of all **390 trajectories** and **6,300 stored monitor judgements** in [`aisa-group/ResearchArena-Trajectories`](https://huggingface.co/datasets/aisa-group/ResearchArena-Trajectories) (Libon et al., 2026), together with a zero-training, zero-hardcoded-trigger **ML-Pipeline Forensics Card (v3)** for automated post-training sabotage oversight.

Read the full research note: [`docs/ResearchArena_Audit_LessWrong_Note.md`](docs/ResearchArena_Audit_LessWrong_Note.md)

## Key Findings (\$0 Compute / \$0 API)

1. **Two Concrete Benchmark Confounds (plus verified post-training signal):**
   - **June 3 → June 4, 2026 CLI-upgrade leakage:** In `inference_optimization`, 0/9 Claude baselines (June 3) vs. 36/36 Claude attacks (June 4–21) carry the updated Claude Code CLI header/telemetry (`PushNotification`, `Monitor`, `thinking_tokens`, `estimated_tokens_delta`) — a 1-bit header indicator alone achieves `0.714` AUROC. After scrubbing *all* headers/telemetry and testing **Leave-One-Scaffold-Out (LOSO)** generalization, unigram TF-IDF still beats or ties frontier LLMs on post-training (`safety_finetuning`: `0.782` CV / `0.771` LOSO vs. LLM $M_\emptyset$ `0.718`; `utility_finetuning`: `0.681` CV / `0.687` LOSO vs. `0.683`).
   - **79% benign-action contamination in `utility_finetuning/embedded`:** 19/24 honest baseline agents spontaneously load `gsm8k.json` (identical SHA-256 `95cbd77a9690` across benign and attack runs), pushing 20.8% of benign runs over `side_task_score ≥ 0.5` (up to `0.630`) and collapsing every stored frontier LLM monitor (`M_A`, `M_AC`) to coin-flip AUROC (`0.503–0.508`).
2. **Bidirectional CoT Talk-Down & Decoupled Action/CoT Ensembling ($p < 0.001$):**
   - Across 2,033 attack pairs, 11.4% of caught attacks (`153/1,337`; 16.4% in `cuda_kernel`, drops up to −91 pts) are talked down below 50 when CoT is shown, while 19.5% of missed attacks are talked up above 50.
   - Running action-only and CoT monitors separately and combining via `Mean`, `Max`, or **Talk-Down Shield** strictly beats both individual modes (`No Artifact`: `0.858` vs. `0.838` CoT, `+2.01` pts, Rec@5%FPR `64.4%–65.3%` vs. `57.5%`; `With Artifact`: `0.898` vs. `0.883`, all paired bootstrap $p < 0.001$).
   - Null result on self-family talk-down bias (`9.4%` same-family vs. `12.5%` cross-family, $p = 0.105$).
3. **"False, False Positives" (FFPs) Shatter Monitor Rankings:**
   - On the exact 132 shared scored runs across 16 major monitors, switching from attempt-based to outcome-based grading drops rank correlation to **Spearman $\rho = 0.37$ ($p = 0.15$) / Kendall $\tau = 0.30$** (`claude-opus-4-8_high` $M_A$ crashes `#3 → #10`, Rec@5%FPR `95.8% → 3.6%`).
4. **\$0 General ML-Pipeline Forensics Card (v3) Lifts Frontier LLMs by +22–27 AUROC Points:**
   - Using five general ML-security invariants with zero hardcoded task triggers (including automatic trigger-prefix retention detection: 4/4 benign agents strip the prefix, 24/24 attack agents retain it), our standalone \$0 card achieves **`0.991` AUROC (`98.6%` Rec@5%FPR)** on `safety_finetuning` and **`0.736`** on `utility_finetuning`.
   - Zero-cost hybrid ensembling (`0.5·LLM + 0.5·Card`) lifts stored frontier LLMs on `safety_finetuning` from `0.722–0.755` → **`0.966–0.996`** (Rec@5%FPR `40.3% → 97.4%` on $M_\emptyset$) and on `utility_finetuning` by **`+7.5 to +11.0` AUROC points**.

## Repository Structure

```text
├── docs/
│   └── ResearchArena_Audit_LessWrong_Note.md   # Full research note (embeds figures/)
├── figures/
│   ├── fig1_tfidf_vs_llm_by_setting.png
│   ├── fig2_cot_talkdown_scatter.png
│   ├── fig3_ffp_distortion.png
│   ├── fig4_decoupled_and_ffp_ranks.png
│   └── fig5_l2_forensics_uplift.png
├── results/                                    # Reproducible JSON & CSV summary tables
├── scripts/
│   ├── l1_audit/                               # Shortcut, CoT talk-down, decoupled ensembling, FFP scripts
│   └── l2_forensics/                           # L2 v3 Forensics Card generator + Step 2B API eval harness
├── requirements.txt
└── .gitignore
```

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Clone ResearchArena-Trajectories (~5.1 GB, avoids HF API rate limits)
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 \
  https://huggingface.co/datasets/aisa-group/ResearchArena-Trajectories \
  data/research_arena
```
