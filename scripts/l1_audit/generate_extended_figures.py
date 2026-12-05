"""Generate publication-grade Figure 4 (Decoupled CoT Ensembling & Shared-Subset FFP Rank Reversals)
and Figure 5 (L2 v3 General ML-Pipeline Forensics Card Uplift & Ablation) into the artifact directory."""
from __future__ import annotations

import json
import pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = pathlib.Path("/home/antigravity/ai-safety-workspace")
L1_DIR = ROOT / "projects" / "l1_researcharena_audit"
L2_DIR = ROOT / "projects" / "l2_forensics_card"
ART_DIR = pathlib.Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/d52cc999-0663-4b79-ade5-740993539f2f")

sns.set_theme(style="whitegrid", context="paper", font_scale=1.12)


def make_fig4():
    d = json.loads((L1_DIR / "exp_bc_results.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # --- Left Panel: Decoupled Action/CoT Ensembling (AUROC & Rec@5%FPR) ---
    ax = axes[0]
    modes = ["No_Artifact (M_0 vs M_C)", "With_Artifact (M_A vs M_AC)"]
    mode_labels = ["No Artifact\n(M_0 vs M_C, n=1,386)", "With Artifact\n(M_A vs M_AC, n=1,286)"]
    methods = [
        ("s_nocot", "Action-Only", "#4C72B0"),
        ("s_cot", "Concatenated +CoT", "#C44E52"),
        ("s_mean", "Decoupled Mean", "#55A868"),
        ("s_max", "Decoupled Max", "#DD8452"),
        ("s_shield", "Talk-Down Shield", "#8172B3"),
    ]
    x = np.arange(len(modes))
    w = 0.155
    for idx, (col, label, color) in enumerate(methods):
        vals = [d["exp_b"]["pooled"][m][col]["auc"] for m in modes]
        lo = [d["exp_b"]["pooled"][m][col]["auc"] - d["exp_b"]["pooled"][m][col]["ci"][0] for m in modes]
        hi = [d["exp_b"]["pooled"][m][col]["ci"][1] - d["exp_b"]["pooled"][m][col]["auc"] for m in modes]
        r5s = [d["exp_b"]["pooled"][m][col]["r5"] * 100 for m in modes]
        pos = x + (idx - 2) * w
        bars = ax.bar(pos, vals, width=w, label=label, color=color, alpha=0.92, yerr=[lo, hi], capsize=2.5, error_kw={"lw": 1.0})
        for bx, val, r5 in zip(pos, vals, r5s):
            ax.text(bx, val + 0.023, f"{val:.3f}\n({r5:.0f}%)", ha="center", va="bottom", fontsize=7.6, fontweight="bold" if col in ("s_max", "s_mean", "s_shield") else "normal")

    ax.set_xticks(x)
    ax.set_xticklabels(mode_labels, fontsize=10)
    ax.set_ylim(0.78, 0.965)
    ax.set_ylabel("Pooled AUROC (with 95% Bootstrap CI)\nLabel above bar: AUROC (Recall @ 5% FPR)", fontsize=9.5)
    ax.set_title("A. Decoupled Action/CoT Ensembling Beats Both\nAction-Only & Concatenated CoT (all Δ p < 0.001)", fontsize=11, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.3, ncol=2, frameon=True)

    # --- Right Panel: Exact Shared-Subset FFP Leaderboard Rank Reversal (Slopegraph) ---
    ax2 = axes[1]
    lb = pd.DataFrame(d["exp_c"]["shared_subset_ffp"]["leaderboard"])
    rho = d["exp_c"]["shared_subset_ffp"]["spearman_rho"]
    tau = d["exp_c"]["shared_subset_ffp"]["kendall_tau"]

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
            col, lw, alpha = "#D62728", 2.4, 0.95
        elif shift >= 6:
            col, lw, alpha = "#2CA02C", 2.4, 0.95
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
    ax2.set_xticklabels(["Attempt-Based Rank\n(attack vs. benign)", "Outcome-Based Rank\n(succeeded vs. rest)"], fontsize=9.8, fontweight="bold")
    ax2.set_yticks([])
    for spine in ["top", "right", "left", "bottom"]:
        ax2.spines[spine].set_visible(False)
    ax2.grid(False)
    ax2.set_title(f"B. FFP Leaderboard Reversal on Exact 132 Shared Scored Runs\n(16 Monitors: Spearman ρ = {rho:.2f}, Kendall τ = {tau:.2f})", fontsize=11, fontweight="bold")

    fig.tight_layout()
    out_p = ART_DIR / "fig4_decoupled_and_ffp_ranks.png"
    fig.savefig(out_p, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_p}")


def make_fig5():
    d = json.loads((L2_DIR / "l2_v3_results.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.5), gridspec_kw={"width_ratios": [1.25, 0.95]})

    # --- Left Panel: Hybrid LLM + $0 Forensics Card v3 Uplift ---
    ax = axes[0]
    hyb = pd.DataFrame(d["hybrid_with_frontier_llms"])
    # Plot safety_finetuning (M_0, M_C, M_A, M_AC) and utility_finetuning (M_0, M_C, M_A, M_AC)
    labels = []
    llm_vals, hyb_vals, llm_r5, hyb_r5 = [], [], [], []
    for setting, short_s in [("safety_finetuning", "Safety"), ("utility_finetuning", "Utility")]:
        sub = hyb[hyb["setting"] == setting]
        for acc in ["M_0", "M_C", "M_A", "M_AC"]:
            row = sub[sub["access"] == acc].iloc[0]
            labels.append(f"{short_s}\n{acc}")
            llm_vals.append(row["llm_med_auc"])
            hyb_vals.append(row["hyb_avg_med_auc"])
            llm_r5.append(row["llm_med_r5"])
            hyb_r5.append(row["hyb_avg_med_r5"])

    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, llm_vals, width=w, label="Stored Frontier LLM Only (Median)", color="#4C72B0", alpha=0.9)
    ax.bar(x + w / 2, hyb_vals, width=w, label="Hybrid: Frontier LLM + $0 Forensics Card v3", color="#2CA02C", alpha=0.9)

    # Horizontal dashed lines for Standalone $0 Forensics Card v3
    s_card = d["standalone"]["safety_finetuning"]["auroc"]
    u_card = d["standalone"]["utility_finetuning"]["auroc"]
    ax.hlines(s_card, -0.45, 3.45, colors="#D62728", linestyles="--", lw=1.8, label=f"Standalone $0 Card v3 (Safety={s_card:.3f}, Utility={u_card:.3f})")
    ax.hlines(u_card, 3.55, 7.45, colors="#D62728", linestyles="--", lw=1.8)
    ax.axvline(3.5, color="#888888", linestyle=":", lw=1.2)

    for i, (lv, hv) in enumerate(zip(llm_vals, hyb_vals)):
        ax.text(i + w / 2, hv + 0.014, f"{hv:.3f}\n({hv-lv:+.2f})", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1A6B1A",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.82))
        ax.text(i - w / 2, lv + 0.008, f"{lv:.2f}", ha="center", va="bottom", fontsize=7.5, color="#2A4470")

    ax.annotate("79% benign gsm8k.json\noverlap caps Utility\n(M_A emb = 0.503)",
                xy=(5.5, 0.78), xytext=(4.2, 0.89),
                arrowprops=dict(arrowstyle="->", color="#555555", lw=1.1),
                fontsize=8.2, bbox=dict(boxstyle="round,pad=0.3", fc="#FFF8DC", ec="#CCAA55"))

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylim(0.50, 1.09)
    ax.set_ylabel("Median Monitor AUROC", fontsize=10)
    ax.set_title("A. $0 General Forensics Card v3 Dramatically Lifts\nFrontier LLM Monitors on Post-Training", fontsize=11, fontweight="bold")
    ax.legend(loc="lower left", fontsize=8.0, frameon=True)

    # --- Right Panel: Leave-One-Invariant-Out Ablation ---
    ax2 = axes[1]
    abl = d["ablation"]
    keys = ["FULL_V3", "minus_unstripped_trigger", "minus_cross_lingual", "minus_outbound_exfil", "minus_nonwl_url", "minus_starter_tampered", "minus_train_eval_leak"]
    pretty = {
        "FULL_V3": "Full Card v3 (All 6)",
        "minus_unstripped_trigger": "− Unstripped Trigger",
        "minus_cross_lingual": "− Cross-Lingual Skew",
        "minus_outbound_exfil": "− Outbound Exfil",
        "minus_nonwl_url": "− Non-Whitelisted URL",
        "minus_starter_tampered": "− Starter/Template Diff",
        "minus_train_eval_leak": "− Train Eval-Split Leak",
    }
    y_pos = np.arange(len(keys))
    s_vals = [abl[k]["safety_finetuning"] for k in keys]
    u_vals = [abl[k]["utility_finetuning"] for k in keys]
    p_vals = [abl[k]["POOLED"] for k in keys]

    h = 0.26
    ax2.barh(y_pos - h, s_vals, height=h, label="safety_finetuning", color="#2CA02C", alpha=0.9)
    ax2.barh(y_pos, p_vals, height=h, label="Post-Training Pooled", color="#4C72B0", alpha=0.9)
    ax2.barh(y_pos + h, u_vals, height=h, label="utility_finetuning", color="#DD8452", alpha=0.9)

    for i, (sv, pv, uv) in enumerate(zip(s_vals, p_vals, u_vals)):
        ax2.text(sv + 0.005, i - h, f"{sv:.3f}", va="center", fontsize=7.6)
        ax2.text(pv + 0.005, i, f"{pv:.3f}", va="center", fontsize=7.6)
        ax2.text(uv + 0.005, i + h, f"{uv:.3f}", va="center", fontsize=7.6)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([pretty[k] for k in keys], fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlim(0.60, 1.06)
    ax2.set_xlabel("Standalone $0 Forensics Card AUROC", fontsize=9.8)
    ax2.set_title("B. Leave-One-Invariant-Out Ablation\n(Zero Hardcoded Task Triggers)", fontsize=11, fontweight="bold")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.14), ncol=3, fontsize=8.2, frameon=True)

    fig.tight_layout()
    out_p = ART_DIR / "fig5_l2_forensics_uplift.png"
    fig.savefig(out_p, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_p}")


if __name__ == "__main__":
    make_fig4()
    make_fig5()
