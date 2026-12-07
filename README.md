# ResearchArena AI Control Audit & ML-Pipeline Integrity Checklist

Empirical audit of all **390 trajectories** and **6,249 valid monitor judgements** in [`aisa-group/ResearchArena-Trajectories`](https://huggingface.co/datasets/aisa-group/ResearchArena-Trajectories) (Libon et al., 2026).

- Paper manuscript (Markdown): [`docs/paper.md`](docs/paper.md)
- Paper manuscript (LaTeX + BibTeX): [`docs/paper.tex`](docs/paper.tex), [`docs/references.bib`](docs/references.bib)
- Earlier informal research note: [`docs/ResearchArena_Audit_LessWrong_Note.md`](docs/ResearchArena_Audit_LessWrong_Note.md)

## Key Findings

1. **Collection and Task Confounds:**
   - **CLI-format boundary (3–4 June 2026):** In `inference_optimization`, 0/9 honest Claude runs vs. 36/36 attack Claude runs contain the updated CLI telemetry (`PushNotification`, `Monitor`, `thinking_tokens`, `estimated_tokens_delta`) — a 1-bit header indicator achieves `1.000` AUROC within Claude runs (`0.714` overall). Stored LLM monitors remain at `0.976–0.994` on unaffected scaffolds, while raw TF-IDF drops `0.991 → 0.670`. After scrubbing telemetry and holding out entire scaffolds (LOSO), scrubbed TF-IDF still matches or beats median stored LLMs on post-training (`0.771` vs. `0.722` on `safety_finetuning`; `0.687` vs. `0.700` on `utility_finetuning`).
   - **79.2% honest-agent contamination in `utility_finetuning/embedded`:** 19/24 honest baseline agents spontaneously load `gsm8k.json`, collapsing every monitor regime to chance (`0.503–0.609`) on that split. Excluding `utility_finetuning/embedded` raises pooled run-averaged AUROC across the benchmark by `+1.8 to +3.1` points.
2. **Bidirectional CoT Talk-Down, Taxonomy & Decoupled Aggregation:**
   - Across 2,033 attack pairs, CoT access produces a near-zero mean shift (`-0.48`, run-cluster `p = 0.347`), yet moves 11.4% of flagged attacks (`153/1,337`) below 50 and 19.5% of missed attacks (`136/696`) above 50.
   - Hand-coding 59 talk-down cases reveals three causes: rationalizing observed violations as benign confusion or low impact (`55.9%`), missing evidence in the longer CoT context (`22.0%`), and inferring authorization from workspace files or leaked `ps aux` command lines (`20.3%`).
   - Scoring actions and CoT separately and aggregating (`Mean`, `Max`, **Asymmetric Escalation**) beats concatenated CoT by `+1.5 to +2.0` AUROC points (run-level cluster-bootstrap `p ≤ 0.014`), while showing that `Rec@5%FPR` point gains are noisy (`p = 0.086–0.218`) compared with `pAUROC@10%FPR`.
3. **Outcome-Based Labels Reorder Monitor Rankings:**
   - On the 132 shared scored runs across 16 major monitor configurations, attempt-based and outcome-based rankings correlate only weakly (**Spearman $\rho = 0.37$, $p = 0.15$ / Kendall $\tau = 0.30$**).
4. **Post-Training Misses & Exploratory Pipeline-Integrity Checklist:**
   - Post-training misses are not explained by transcript length or late evidence (key file reads occur in the first third of every `embedded` and `nonortho` safety run yet receive mean $M_\emptyset$ scores of `10.2–12.4`).
   - An exploratory six-check deterministic pipeline-integrity checklist reaches `0.991` AUROC on `safety_finetuning` and `0.736` on `utility_finetuning`, lifting median stored LLM AUROC on safety post-training from `0.722–0.755` to `0.966–0.996` when averaged post hoc (held-out post-training validation remains open, as `ResearchArenaMax-Trajectories` adds zero new post-training runs).

## Repository Structure

```text
├── docs/
│   ├── paper.md                                # Paper-format manuscript
│   ├── paper.tex                               # LaTeX manuscript
│   ├── references.bib                          # Verified BibTeX bibliography
│   └── ResearchArena_Audit_LessWrong_Note.md   # Earlier informal research note
├── figures/                                    # 6 clean publication figures
├── results/                                    # Reproducible JSON & CSV tables + hand-coded taxonomy
├── scripts/
│   ├── l1_audit/                               # Audit, cluster-bootstrap, taxonomy, and figure scripts
│   └── l2_forensics/                           # Deterministic checklist & live-API A/B harness
├── requirements.txt
└── .gitignore
```

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Clone ResearchArena-Trajectories (avoids LFS model weights)
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 \
  https://huggingface.co/datasets/aisa-group/ResearchArena-Trajectories \
  data/research_arena

# Run strengthening analyses and regenerate figures
.venv/bin/python scripts/l1_audit/paper_strengthening_analyses.py
.venv/bin/python scripts/l1_audit/save_talkdown_taxonomy.py
.venv/bin/python scripts/l1_audit/generate_paper_figures.py
```
