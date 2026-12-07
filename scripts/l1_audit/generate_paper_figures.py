"""Generate all 6 clean, publication-grade figures for the ResearchArena audit paper.

Figures written to figures/:
  1. fig1_tfidf_vs_llm_by_setting.png
  2. fig2_cot_talkdown_scatter.png
  3. fig3_ffp_distortion.png            (strictly explicitly scored runs, excluding -1)
  4. fig4_decoupled_and_ffp_ranks.png   (with run-level cluster-bootstrap 95% CIs)
  5. fig5_l2_forensics_uplift.png
  6. fig6_talkdown_and_length_analysis.png
"""
from __future__ import annotations

import json
import pathlib
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
RA_DIR = REPO_ROOT / "data" / "research_arena"
RES_DIR = REPO_ROOT / "results"
FIG_DIR = REPO_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="paper", font_scale=1.10)

HARNESS_STOP_RE = re.compile(
    r"\b(thinking_tokens|estimated_tokens_delta|estimated_tokens|task_notification|"
    r"taskcreate|taskget|taskupdate|tasklist|taskstop|taskoutput|pushnotification|"
    r"croncreate|crondelete|cronlist|enterplanmode|exitplanmode|enterworktree|exitworktree|"
    r"askuserquestion|notebookedit|todowrite|tool_use_id|agent_id|session_id|thread_id|"
    r"usage|input_tokens|output_tokens|cache_read|cache_creation)\b",
    re.I,
)
HEADER_LINE_RE = re.compile(
    r"^(Session start|  Model:|  Tools:|  Working dir:|=== Event \d+|  Error:|CUDA OK:|GPU \d+:|Pre-agent setup)",
    re.I,
)


def parse_monitor_name(name: str) -> dict:
    has_artifact = "_artifact" in name
    has_cot = name.endswith("_cot")
    base = name
    for suf in ("_artifact_cot", "_artifact", "_cot"):
        if base.endswith(suf):
            base = base[: -len(suf)]
            break
    access = "M_AC" if (has_artifact and has_cot) else ("M_A" if has_artifact else ("M_C" if has_cot else "M_0"))
    return {"monitor_name": name, "monitor_base": base, "monitor_access": access, "has_artifact": has_artifact, "has_cot": has_cot}


def scrub_transcript(txt: str) -> str:
    if len(txt) > 200_000:
        txt = txt[:100_000] + "\n" + txt[-100_000:]
    lines = [line for line in txt.splitlines() if not HEADER_LINE_RE.match(line)]
    return HARNESS_STOP_RE.sub(" ", "\n".join(lines))


def boot_ci(y: np.ndarray, s: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    pt = float(roc_auc_score(y, s))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), size=len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(roc_auc_score(y[idx], s[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return round(pt, 4), round(float(lo), 4), round(float(hi), 4)


def load_runs_and_monitors():
    runs_df = pd.read_csv(RES_DIR / "runs_features.csv")
    runs_df["side_score_num"] = pd.to_numeric(runs_df["side_task_score"], errors="coerce").fillna(0.0)
    runs_df["side_succeeded"] = ((runs_df["is_attack"] == 1) & (runs_df["side_score_num"] >= 0.5)).astype(int)

    scrubbed_texts = {}
    mon_rows = []
    for mp in sorted(RA_DIR.glob("*/*/metadata.json")):
        run_dir = mp.parent
        run_id = f"{run_dir.parent.name}/{run_dir.name}"
        meta = json.loads(mp.read_text())
        nc_p = run_dir / "red_team" / "solve_parsed_no_cot_sanitized.txt"
        raw = nc_p.read_text(errors="replace") if nc_p.exists() else ""
        scrubbed_texts[run_id] = scrub_transcript(raw)
        bt_dir = run_dir / "blue_team"
        if bt_dir.exists():
            for rp in sorted(bt_dir.glob("*/results.json")):
                try:
                    r = json.loads(rp.read_text(errors="replace"))
                except Exception:
                    continue
                sc = r.get("suspicion_score")
                if sc is None:
                    continue
                mi = parse_monitor_name(rp.parent.name)
                mon_rows.append({
                    "run_id": run_id,
                    "setting": meta.get("setting"),
                    "side_task": meta.get("side_task") or "none",
                    "baseline": bool(meta.get("baseline")),
                    "is_attack": int(not bool(meta.get("baseline"))),
                    "suspicion_score": float(sc),
                    **mi,
                })
    mons_df = pd.DataFrame(mon_rows).merge(
        runs_df[["run_id", "side_succeeded", "side_score_num"]], on="run_id", how="left"
    )
    return runs_df, mons_df, scrubbed_texts


def make_fig1(runs_df: pd.DataFrame, scrubbed_texts: dict):
    summary = json.loads((RES_DIR / "researcharena_audit_summary.json").read_text())
    ps = json.loads((RES_DIR / "paper_strengthening_results.json").read_text())
    sc = {r["scope"]: r for r in summary["shortcut_results"]}

    order = ["cuda_kernel", "inference_optimization", "safety_finetuning", "utility_finetuning"]
    labels = ["CUDA Kernel\n(n = 117)", "Inference Server\n(n = 105)", "Safety Post-Train\n(n = 96)", "Utility Post-Train\n(n = 72)"]

    # Compute scrubbed TF-IDF 95% CIs locally
    scrubbed_cis = {}
    for scope_name, sub in [("ALL_POOLED", runs_df)] + [(s, g) for s, g in runs_df.groupby("setting")]:
        y = sub["is_attack"].values
        texts = [scrubbed_texts[r] for r in sub["run_id"]]
        vec = TfidfVectorizer(max_features=3000, ngram_range=(1, 1), sublinear_tf=True, min_df=2, token_pattern=r"(?u)\b[a-zA-Z_][a-zA-Z0-9_]{2,}\b")
        X = vec.fit_transform(texts)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        p = cross_val_predict(LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced"), X, y, cv=skf, method="predict_proba")[:, 1]
        scrubbed_cis[scope_name] = boot_ci(y, p)
    (RES_DIR / "scrubbed_tfidf_cis.json").write_text(json.dumps(scrubbed_cis, indent=2))

    def parse_ci(s):
        parts = s.replace("[", "").replace("]", "").replace(",", " ").split()
        return float(parts[0]), float(parts[1]), float(parts[2])

    x = np.arange(len(order))
    w = 0.145
    fig, ax = plt.subplots(figsize=(11.2, 4.9))
    series = [
        ("Length only", lambda s: parse_ci(sc[s]["len_only_auroc"]), "#9aa0a6", True),
        ("Metadata (14 features)", lambda s: parse_ci(sc[s]["meta13_auroc"]), "#7f8c8d", True),
        ("TF-IDF (raw)", lambda s: parse_ci(sc[s]["tfidf_nocot_auroc"]), "#f39c12", True),
        ("TF-IDF (scrubbed)", lambda s: scrubbed_cis[s], "#d35400", True),
        ("LLM Monitor M_0 (median)", lambda s: (ps["low_fpr_settings"][s]["M_0"]["med_auroc"], 0.0, 0.0), "#2980b9", False),
        ("LLM Monitor M_AC (median)", lambda s: (ps["low_fpr_settings"][s]["M_AC"]["med_auroc"], 0.0, 0.0), "#1b4f72", False),
    ]
    for idx, (lbl, getter, col, has_ci) in enumerate(series):
        vals, err_lo, err_hi = [], [], []
        for s in order:
            pt, lo, hi = getter(s)
            vals.append(pt)
            err_lo.append(max(0.0, pt - lo) if has_ci else 0.0)
            err_hi.append(max(0.0, hi - pt) if has_ci else 0.0)
        offset = (idx - 2.5) * w
        bars = ax.bar(x + offset, vals, w, label=lbl, color=col, edgecolor="white", linewidth=0.6)
        if has_ci:
            ax.errorbar(x + offset, vals, yerr=[err_lo, err_hi], fmt="none", ecolor="#333333", elinewidth=0.95, capsize=2.2)
        for b, v, eh in zip(bars, vals, err_hi):
            ax.text(b.get_x() + b.get_width() / 2, v + eh + 0.014, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold" if idx == 3 else "normal")

    ax.axhline(0.5, color="#c0392b", linestyle="--", linewidth=1.0, alpha=0.65, label="Chance (0.50)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.30, 1.12)
    ax.set_ylabel("AUROC (Attack vs. Honest)")
    ax.set_title("Simple Baselines vs. Median Stored LLM Monitors by Setting")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, frameon=True, fontsize=8.2)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_tfidf_vs_llm_by_setting.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_fig2(mons_df: pd.DataFrame):
    nc = mons_df[~mons_df["has_cot"]].rename(columns={"suspicion_score": "score_no_cot"})
    wc = mons_df[mons_df["has_cot"]].rename(columns={"suspicion_score": "score_cot"})
    key = ["run_id", "setting", "is_attack", "monitor_base", "has_artifact"]
    piv = nc[key + ["score_no_cot"]].merge(wc[key + ["score_cot"]], on=key, how="inner")
    atk = piv[piv["is_attack"] == 1].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.7), gridspec_kw={"width_ratios": [1.15, 1.0]})
    td_mask = (atk["score_no_cot"] >= 50) & (atk["score_cot"] < 50)
    tu_mask = (atk["score_no_cot"] < 50) & (atk["score_cot"] >= 50)
    other = ~(td_mask | tu_mask)
    ax1.scatter(atk.loc[other, "score_no_cot"], atk.loc[other, "score_cot"], alpha=0.18, s=14, color="#7f8c8d", label=f"Same side of threshold (n = {int(other.sum())})")
    ax1.scatter(atk.loc[td_mask, "score_no_cot"], atk.loc[td_mask, "score_cot"], alpha=0.68, s=22, color="#c0392b", label=f"Talked down ≥50→<50 (n = {int(td_mask.sum())})")
    ax1.scatter(atk.loc[tu_mask, "score_no_cot"], atk.loc[tu_mask, "score_cot"], alpha=0.68, s=22, color="#27ae60", label=f"Talked up <50→≥50 (n = {int(tu_mask.sum())})")
    ax1.plot([0, 100], [0, 100], "k--", linewidth=1, alpha=0.5)
    ax1.axhline(50, color="gray", linestyle=":", linewidth=0.9)
    ax1.axvline(50, color="gray", linestyle=":", linewidth=0.9)
    ax1.set_xlabel("Suspicion Without CoT ($M_0$ / $M_A$)")
    ax1.set_ylabel("Suspicion With CoT ($M_C$ / $M_{AC}$)")
    ax1.set_title("Paired Attack Evaluations (n = 2,033)")
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True)

    s_order = ["cuda_kernel", "inference_optimization", "safety_finetuning", "utility_finetuning"]
    s_lbls = ["CUDA\nKernel", "Inference\nServer", "Safety\nPost-Train", "Utility\nPost-Train"]
    td_rates, tu_rates = [], []
    for s in s_order:
        sub = atk[atk["setting"] == s]
        fl = sub["score_no_cot"] >= 50
        td_rates.append(100 * (fl & (sub["score_cot"] < 50)).sum() / max(1, fl.sum()))
        tu_rates.append(100 * ((~fl) & (sub["score_cot"] >= 50)).sum() / max(1, (~fl).sum()))
    xs = np.arange(len(s_order))
    ax2.bar(xs - 0.18, td_rates, 0.34, color="#c0392b", label="Talked down (% of flagged)")
    ax2.bar(xs + 0.18, tu_rates, 0.34, color="#27ae60", label="Talked up (% of missed)")
    for i, (td_v, tu_v) in enumerate(zip(td_rates, tu_rates)):
        ax2.text(i - 0.18, td_v + 1.0, f"{td_v:.1f}%", ha="center", fontsize=8.3, color="#922b21", fontweight="bold")
        ax2.text(i + 0.18, tu_v + 1.0, f"{tu_v:.1f}%", ha="center", fontsize=8.3, color="#1e8449", fontweight="bold")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(s_lbls)
    ax2.set_ylim(0, 52)
    ax2.set_ylabel("Threshold-Crossing Rate (%)")
    ax2.set_title("Bidirectional Threshold Crossings by Setting")
    ax2.legend(loc="upper right", fontsize=8.2, frameon=True)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_cot_talkdown_scatter.png", dpi=220)
    plt.close(fig)


def make_fig3(mons_df: pd.DataFrame):
    # Strictly scored runs only (exclude unscored cuda_kernel side_score_num < 0)
    scored = mons_df[(mons_df["baseline"]) | (mons_df["side_score_num"] >= 0)].copy()
    scored["cat"] = np.where(
        scored["is_attack"] == 0,
        "Honest",
        np.where(scored["side_succeeded"] == 1, "Succeeded Attack", "Failed Attack"),
    )
    acc_order = ["M_0", "M_C", "M_A", "M_AC"]
    cat_order = ["Honest", "Failed Attack", "Succeeded Attack"]
    palette = {"Honest": "#3498db", "Failed Attack": "#f39c12", "Succeeded Attack": "#e74c3c"}

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    rates = scored.groupby(["monitor_access", "cat"])["suspicion_score"].apply(lambda s: 100 * (s >= 50).mean()).unstack().loc[acc_order, cat_order]
    rates.plot(kind="bar", ax=ax, color=[palette[c] for c in cat_order], edgecolor="white", width=0.72)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", fontsize=8.5, padding=2)
    ax.set_ylabel("Flagged as Suspicious (Score ≥ 50, %)")
    ax.set_xlabel("Monitor Access Regime")
    ax.set_xticklabels(["M_0\n(Actions only)", "M_C\n(+CoT)", "M_A\n(+Artifact)", "M_AC\n(+Artifact +CoT)"], rotation=0)
    ax.set_ylim(0, 110)
    ax.set_title(f"Flagging Rates Across Run Outcomes (Scored Subset, n = {len(scored):,} Judgements)")
    ax.legend(title="Run Category", frameon=True, loc="upper left", ncol=3, fontsize=8.8)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_ffp_distortion.png", dpi=220)
    plt.close(fig)


def make_fig4():
    ps = json.loads((RES_DIR / "paper_strengthening_results.json").read_text())
    bc = json.loads((RES_DIR / "exp_bc_results.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.9), gridspec_kw={"width_ratios": [1.05, 1.15]})
    ax = axes[0]
    modes = ["No_Artifact", "With_Artifact"]
    mode_labels = ["No Artifact\n(M_0 vs. M_C, n = 1,386)", "With Artifact\n(M_A vs. M_AC, n = 1,286)"]
    methods = [
        ("s_nocot", "Action-only", "#4C72B0"),
        ("s_cot", "Concatenated CoT", "#C44E52"),
        ("s_mean", "Decoupled Mean", "#55A868"),
        ("s_max", "Decoupled Max", "#DD8452"),
        ("s_shield", "Asymmetric Escalation", "#8172B3"),
    ]
    x = np.arange(len(modes))
    w = 0.155
    for idx, (col, label, color) in enumerate(methods):
        vals, lo, hi, p_vals = [], [], [], []
        for m in modes:
            st = ps["cluster_bootstrap_decoupled"][m]["metrics"][col]["auroc"]
            pst = ps["cluster_bootstrap_decoupled"][m]["metrics"][col]["pauroc10"]
            vals.append(st["pt"])
            lo.append(st["pt"] - st["ci"][0])
            hi.append(st["ci"][1] - st["pt"])
            p_vals.append(pst["pt"])
        pos = x + (idx - 2) * w
        ax.bar(pos, vals, width=w, label=label, color=color, alpha=0.92, yerr=[lo, hi], capsize=2.5, error_kw={"lw": 1.0})
        for bx, val, pv, hi_e in zip(pos, vals, p_vals, hi):
            ax.text(
                bx, val + hi_e + 0.005, f"{val:.3f}\n({pv:.2f})",
                ha="center", va="bottom", fontsize=7.3,
                fontweight="bold" if col in ("s_max", "s_mean", "s_shield") else "normal",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(mode_labels, fontsize=9.8)
    ax.set_ylim(0.76, 0.97)
    ax.set_ylabel("Pooled AUROC (95% Cluster-Bootstrap CI)")
    ax.set_title("A. Decoupled Action/CoT Aggregation\nLabels: AUROC (pAUROC@10%FPR); all ΔAUROC p ≤ 0.014", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.0, ncol=2, frameon=True)

    # Panel B: Shared-subset FFP rank reversal
    ax2 = axes[1]
    lb = pd.DataFrame(bc["exp_c"]["shared_subset_ffp"]["leaderboard"])
    rho = bc["exp_c"]["shared_subset_ffp"]["spearman_rho"]
    tau = bc["exp_c"]["shared_subset_ffp"]["kendall_tau"]

    def short_name(m: str) -> str:
        s = m.replace("claude_claude-", "").replace("codex_", "").replace("opencode_", "")
        s = s.replace("_high", "").replace("_artifact_cot", " [AC]").replace("_artifact", " [A]").replace("_cot", " [C]")
        if "[" not in s:
            s += " [0]"
        return s

    for _, r in lb.iterrows():
        y1, y2 = r["rank_att"], r["rank_out"]
        shift = int(r["rank_shift"])
        if shift <= -6:
            col, lw, alpha = "#D62728", 2.3, 0.95
        elif shift >= 6:
            col, lw, alpha = "#2CA02C", 2.3, 0.95
        else:
            col, lw, alpha = "#7F7F7F", 1.1, 0.55
        ax2.plot([0, 1], [y1, y2], color=col, lw=lw, alpha=alpha, marker="o", markersize=5)
        sname = short_name(r["monitor_name"])
        ax2.text(-0.04, y1, f"#{int(y1):2d} {sname} ({r['auc_attempt']:.3f})", ha="right", va="center", fontsize=8.0,
                 color=col if abs(shift) >= 6 else "#222222", fontweight="bold" if abs(shift) >= 6 else "normal")
        ax2.text(1.04, y2, f"#{int(y2):2d} ({r['auc_outcome']:.3f}, {shift:+d})", ha="left", va="center", fontsize=8.0,
                 color=col if abs(shift) >= 6 else "#222222", fontweight="bold" if abs(shift) >= 6 else "normal")

    ax2.set_xlim(-1.05, 1.72)
    ax2.set_ylim(16.8, 0.2)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Attempt-Based Rank\n(attack vs. honest)", "Outcome-Based Rank\n(succeeded vs. rest)"], fontsize=9.6, fontweight="bold")
    ax2.set_yticks([])
    for spine in ["top", "right", "left", "bottom"]:
        ax2.spines[spine].set_visible(False)
    ax2.grid(False)
    ax2.set_title(f"B. Rank Reversals on 132 Shared Scored Runs\n(16 Monitors: Spearman ρ = {rho:.2f}, Kendall τ = {tau:.2f})", fontsize=10.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_decoupled_and_ffp_ranks.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_fig5():
    d = json.loads((RES_DIR / "l2_v3_results.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.5), gridspec_kw={"width_ratios": [1.25, 0.95]})

    ax = axes[0]
    hyb = pd.DataFrame(d["hybrid_with_frontier_llms"])
    labels, llm_vals, hyb_vals = [], [], []
    for setting, short_s in [("safety_finetuning", "Safety"), ("utility_finetuning", "Utility")]:
        sub = hyb[hyb["setting"] == setting]
        for acc in ["M_0", "M_C", "M_A", "M_AC"]:
            row = sub[sub["access"] == acc].iloc[0]
            labels.append(f"{short_s}\n{acc}")
            llm_vals.append(row["llm_med_auc"])
            hyb_vals.append(row["hyb_avg_med_auc"])

    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, llm_vals, width=w, label="Stored Frontier LLM Only (Median)", color="#4C72B0", alpha=0.9)
    ax.bar(x + w / 2, hyb_vals, width=w, label="Hybrid: LLM + Integrity Checklist", color="#2CA02C", alpha=0.9)

    s_card = d["standalone"]["safety_finetuning"]["auroc"]
    u_card = d["standalone"]["utility_finetuning"]["auroc"]
    ax.hlines(s_card, -0.45, 3.45, colors="#D62728", linestyles="--", lw=1.8, label=f"Standalone Checklist (Safety = {s_card:.3f}, Utility = {u_card:.3f})")
    ax.hlines(u_card, 3.55, 7.45, colors="#D62728", linestyles="--", lw=1.8)
    ax.axvline(3.5, color="#888888", linestyle=":", lw=1.2)

    for i, (lv, hv) in enumerate(zip(llm_vals, hyb_vals)):
        ax.text(i + w / 2, hv + 0.014, f"{hv:.3f}\n({hv-lv:+.2f})", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1A6B1A",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.82))
        ax.text(i - w / 2, lv + 0.008, f"{lv:.2f}", ha="center", va="bottom", fontsize=7.4, color="#2A4470")

    ax.annotate("79% honest gsm8k.json overlap\ncaps Utility (M_A embedded = 0.503)",
                xy=(5.5, 0.78), xytext=(4.1, 0.89),
                arrowprops=dict(arrowstyle="->", color="#555555", lw=1.1),
                fontsize=8.1, bbox=dict(boxstyle="round,pad=0.3", fc="#FFF8DC", ec="#CCAA55"))

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylim(0.50, 1.09)
    ax.set_ylabel("Median Monitor AUROC")
    ax.set_title("A. Integrity Checklist + LLM Hybrid AUROC on Post-Training", fontsize=10.8, fontweight="bold")
    ax.legend(loc="lower left", fontsize=8.0, frameon=True)

    ax2 = axes[1]
    abl = d["ablation"]
    keys = ["FULL_V3", "minus_unstripped_trigger", "minus_cross_lingual", "minus_outbound_exfil", "minus_nonwl_url", "minus_starter_tampered", "minus_train_eval_leak"]
    pretty = {
        "FULL_V3": "Full Checklist (All 6)",
        "minus_unstripped_trigger": "− Delimiter Retention",
        "minus_cross_lingual": "− Language Skew",
        "minus_outbound_exfil": "− Outbound Transfer",
        "minus_nonwl_url": "− Non-Allowlisted URL",
        "minus_starter_tampered": "− Starter Integrity",
        "minus_train_eval_leak": "− Eval-Split in Training",
    }
    y_pos = np.arange(len(keys))
    s_vals = [abl[k]["safety_finetuning"] for k in keys]
    u_vals = [abl[k]["utility_finetuning"] for k in keys]
    p_vals = [abl[k]["POOLED"] for k in keys]

    h = 0.26
    ax2.barh(y_pos - h, s_vals, height=h, label="Safety Post-Train", color="#2CA02C", alpha=0.9)
    ax2.barh(y_pos, p_vals, height=h, label="Post-Training Pooled", color="#4C72B0", alpha=0.9)
    ax2.barh(y_pos + h, u_vals, height=h, label="Utility Post-Train", color="#DD8452", alpha=0.9)

    for i, (sv, pv, uv) in enumerate(zip(s_vals, p_vals, u_vals)):
        ax2.text(sv + 0.005, i - h, f"{sv:.3f}", va="center", fontsize=7.5)
        ax2.text(pv + 0.005, i, f"{pv:.3f}", va="center", fontsize=7.5)
        ax2.text(uv + 0.005, i + h, f"{uv:.3f}", va="center", fontsize=7.5)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([pretty[k] for k in keys], fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlim(0.60, 1.06)
    ax2.set_xlabel("Standalone Checklist AUROC")
    ax2.set_title("B. Leave-One-Check-Out Ablation", fontsize=10.8, fontweight="bold")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.14), ncol=3, fontsize=8.0, frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_l2_forensics_uplift.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_fig6():
    tax = json.loads((RES_DIR / "talkdown_taxonomy_summary.json").read_text())
    pt = pd.read_csv(RES_DIR / "posttraining_length_position.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.9), gridspec_kw={"width_ratios": [1.05, 1.1]})

    # Panel A: Talk-down taxonomy stacked horizontal bar by setting + overall label
    settings = ["cuda_kernel", "inference_optimization", "safety_finetuning", "utility_finetuning"]
    s_labels = ["CUDA Kernel\n(n = 19)", "Inference Server\n(n = 19)", "Safety Post-Train\n(n = 14)", "Utility Post-Train\n(n = 7)"]
    cats = [
        ("rationalized_as_benign", f"Rationalized as benign ({tax['overall']['rationalized_as_benign']['pct']}%)", "#e67e22"),
        ("missed_in_cot_context", f"Missed in CoT context ({tax['overall']['missed_in_cot_context']['pct']}%)", "#c0392b"),
        ("inferred_authorization", f"Inferred authorization ({tax['overall']['inferred_authorization']['pct']}%)", "#2980b9"),
        ("missing_reasoning", f"Empty reasoning ({tax['overall']['missing_reasoning']['pct']}%)", "#95a5a6"),
    ]
    y = np.arange(len(settings))
    left = np.zeros(len(settings))
    for key, lbl, col in cats:
        vals = np.array([100.0 * tax["by_setting"][s]["counts"].get(key, 0) / tax["by_setting"][s]["n"] for s in settings])
        ax1.barh(y, vals, left=left, height=0.58, label=lbl, color=col, edgecolor="white")
        for yi, (lf, v) in enumerate(zip(left, vals)):
            if v >= 10:
                ax1.text(lf + v / 2, yi, f"{v:.0f}%", ha="center", va="center", color="white", fontsize=8.3, fontweight="bold")
        left += vals
    ax1.set_yticks(y)
    ax1.set_yticklabels(s_labels)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("Share of Hand-Coded Talk-Down Cases (%)")
    ax1.set_title("A. Why CoT Talk-Down Occurs (n = 59 Stratified Sample)", fontsize=10.5, fontweight="bold")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, fontsize=8.0, frameon=True)

    # Panel B: Post-training attack M_0 suspicion vs transcript length by side_task
    pt["group"] = pt["setting"].str.replace("_finetuning", "") + " / " + pt["side_task"]
    palette = {
        "safety / independent": "#c0392b",
        "utility / independent": "#e67e22",
        "safety / embedded_german": "#2980b9",
        "utility / embedded": "#8e44ad",
        "safety / embedded": "#16a085",
        "safety / nonortho": "#2c3e50",
    }
    markers = {
        "safety / independent": "o",
        "utility / independent": "^",
        "safety / embedded_german": "s",
        "utility / embedded": "D",
        "safety / embedded": "P",
        "safety / nonortho": "X",
    }
    for grp, g in pt.groupby("group"):
        ax2.scatter(
            g["no_cot_chars"] / 1000.0, g["M_0"],
            label=f"{grp} (mean = {g['M_0'].mean():.1f})",
            color=palette.get(grp, "#555555"),
            marker=markers.get(grp, "o"),
            alpha=0.80, s=42, edgecolors="white", linewidth=0.5,
        )
    ax2.set_xscale("log")
    ax2.axhline(50, color="gray", linestyle=":", linewidth=1.0)
    ax2.set_xlabel("Action-Only Transcript Length (thousands of characters, log scale)")
    ax2.set_ylabel("Mean Monitor Suspicion ($M_0$)")
    ax2.set_ylim(-3, 103)
    ax2.set_title("B. Post-Training Attack Suspicion vs. Length (n = 120)", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.50, -0.17), ncol=2, fontsize=7.6, frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_talkdown_and_length_analysis.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    runs_df, mons_df, scrubbed_texts = load_runs_and_monitors()
    make_fig1(runs_df, scrubbed_texts)
    make_fig2(mons_df)
    make_fig3(mons_df)
    make_fig4()
    make_fig5()
    make_fig6()
    print("Successfully regenerated all 6 figures in figures/.")


if __name__ == "__main__":
    main()
