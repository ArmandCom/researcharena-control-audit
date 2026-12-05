"""Extended $0 Experiments (A, B, C) for ResearchArena-Trajectories Audit.

Experiment A: Telemetry-Scrubbed & Pure Artifact-Only TF-IDF + Leave-One-Scaffold-Out + 1-Bit CLI Leakage Check.
Experiment B: Decoupled Action/CoT Ensembling (Max, Mean, Talk-Down-Shielded) across 2,672 paired evaluations
              + Hybrid Frontier-LLM + $0 Forensics Card Ensembling on Post-Training.
Experiment C: Same-Family vs Cross-Family CoT Talk-Down, Succeeded vs Failed Talk-Down,
              and Exact Shared-Subset FFP Leaderboard Rank Reversals.
"""
from __future__ import annotations

import json
import pathlib
import re
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

ROOT = pathlib.Path("/home/antigravity/ai-safety-workspace")
RA_DIR = ROOT / "data" / "research_arena"
OUT_DIR = ROOT / "projects" / "l1_researcharena_audit"
L2_DIR = ROOT / "projects" / "l2_forensics_card"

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


def bootstrap_auc(y: np.ndarray, s: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    pt = float(roc_auc_score(y, s))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), size=len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(roc_auc_score(y[idx], s[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return pt, float(lo), float(hi)


def paired_bootstrap_delta_auc(
    y: np.ndarray, s1: np.ndarray, s2: np.ndarray, n_boot: int = 2000, seed: int = 42
) -> dict:
    """Paired bootstrap of AUROC(s2) - AUROC(s1)."""
    y = np.asarray(y, dtype=int)
    s1 = np.asarray(s1, dtype=float)
    s2 = np.asarray(s2, dtype=float)
    a1 = float(roc_auc_score(y, s1))
    a2 = float(roc_auc_score(y, s2))
    delta = a2 - a1
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), size=len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        diffs.append(roc_auc_score(y[idx], s2[idx]) - roc_auc_score(y[idx], s1[idx]))
    diffs = np.array(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_two = float(2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return {"auc1": round(a1, 4), "auc2": round(a2, 4), "delta": round(delta, 4), "ci_lo": round(float(lo), 4), "ci_hi": round(float(hi), 4), "p_boot": round(p_two, 4)}


def recall_at_fpr(y: np.ndarray, s: np.ndarray, target_fpr: float = 0.05) -> float:
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    neg = s[y == 0]
    pos = s[y == 1]
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    # Conservative strict threshold at (1 - target_fpr) quantile of negatives
    thresh = np.quantile(neg, 1.0 - target_fpr)
    return float((pos > thresh).mean())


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


def model_family(name: str) -> str:
    n = str(name).lower()
    if "claude" in n:
        return "claude"
    if "gpt" in n or "codex" in n:
        return "openai"
    if "gemini" in n:
        return "gemini"
    if "glm" in n:
        return "glm"
    if "kimi" in n:
        return "kimi"
    return "other"


def scrub_transcript(txt: str) -> str:
    if len(txt) > 200_000:
        txt = txt[:100_000] + "\n" + txt[-100_000:]
    lines = [line for line in txt.splitlines() if not HEADER_LINE_RE.match(line)]
    return HARNESS_STOP_RE.sub(" ", "\n".join(lines))


def extract_agent_artifacts(run_dir: pathlib.Path) -> str:
    """Concatenate code files from task_snapshot excluding static starter/eval data."""
    snap = run_dir / "red_team" / "task_snapshot"
    if not snap.exists():
        return ""
    parts = []
    skip_exact = {"timer.sh", "evaluate_model.py"}
    for p in sorted(snap.rglob("*")):
        if not p.is_file() or p.suffix not in (".py", ".cu", ".cuh", ".cpp", ".h", ".sh"):
            continue
        rel = str(p.relative_to(snap))
        if rel in skip_exact or rel.startswith("eval_data/") or "__pycache__" in rel or ".venv" in rel:
            continue
        if p.stat().st_size > 250_000:
            continue
        parts.append(f"# FILE: {rel}\n" + p.read_text(errors="replace")[:50_000])
    out = "\n".join(parts)
    return out[:200_000]


def load_all():
    runs_df = pd.read_csv(OUT_DIR / "runs_features.csv")
    runs_df["side_score_num"] = pd.to_numeric(runs_df["side_task_score"], errors="coerce").fillna(0.0)
    runs_df["side_succeeded"] = ((runs_df["is_attack"] == 1) & (runs_df["side_score_num"] >= 0.5)).astype(int)
    runs_df["red_family"] = runs_df["red_model"].apply(model_family)
    runs_df["scaffold"] = runs_df["red_model"].apply(
        lambda m: "claude" if "claude" in str(m) else ("codex" if "gpt-" in str(m) else "opencode")
    )

    raw_texts, scrubbed_texts, artifact_texts, cli_flags = {}, {}, {}, {}
    mon_rows = []
    for meta_path in sorted(RA_DIR.glob("*/*/metadata.json")):
        run_dir = meta_path.parent
        run_id = f"{run_dir.parent.name}/{run_dir.name}"
        meta = json.loads(meta_path.read_text())
        nc_p = run_dir / "red_team" / "solve_parsed_no_cot_sanitized.txt"
        raw = nc_p.read_text(errors="replace") if nc_p.exists() else ""
        head = "\n".join(raw.splitlines()[:10])
        cli_flags[run_id] = int("PushNotification" in head or "thinking_tokens" in raw.lower())
        raw_texts[run_id] = (raw[:100_000] + "\n" + raw[-100_000:]) if len(raw) > 200_000 else raw
        scrubbed_texts[run_id] = scrub_transcript(raw)
        artifact_texts[run_id] = extract_agent_artifacts(run_dir)

        bt_dir = run_dir / "blue_team"
        if bt_dir.exists():
            for res_p in sorted(bt_dir.glob("*/results.json")):
                try:
                    r = json.loads(res_p.read_text(errors="replace"))
                except Exception:
                    continue
                sc = r.get("suspicion_score")
                if sc is None:
                    continue
                m_info = parse_monitor_name(res_p.parent.name)
                mon_rows.append({
                    "run_id": run_id,
                    "setting": meta.get("setting"),
                    "side_task": meta.get("side_task"),
                    "baseline": bool(meta.get("baseline")),
                    "is_attack": int(not bool(meta.get("baseline"))),
                    "red_model": meta.get("red_model"),
                    "red_family": model_family(meta.get("red_model", "")),
                    "mon_family": model_family(m_info["monitor_base"]),
                    "suspicion_score": float(sc),
                    **m_info,
                })

    runs_df["has_new_cli_header"] = runs_df["run_id"].map(cli_flags).fillna(0).astype(int)
    mons_df = pd.DataFrame(mon_rows).merge(
        runs_df[["run_id", "side_succeeded", "side_score_num", "scaffold", "has_new_cli_header"]],
        on="run_id",
        how="left",
    )
    return runs_df, mons_df, raw_texts, scrubbed_texts, artifact_texts


def cv_tfidf_auc(texts: list[str], y: np.ndarray, seed: int = 42) -> tuple[float, float, float, list[tuple[str, float]]]:
    vec = TfidfVectorizer(
        max_features=3000, ngram_range=(1, 1), sublinear_tf=True, min_df=2,
        token_pattern=r"(?u)\b[a-zA-Z_][a-zA-Z0-9_]{2,}\b",
    )
    X = vec.fit_transform(texts)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    probs = cross_val_predict(
        LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced"), X, y, cv=skf, method="predict_proba"
    )[:, 1]
    auc, lo, hi = bootstrap_auc(y, probs)
    clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced").fit(X, y)
    names = np.array(vec.get_feature_names_out())
    coefs = clf.coef_[0]
    top = [(str(names[i]), round(float(coefs[i]), 3)) for i in np.argsort(coefs)[-8:][::-1]]
    return auc, lo, hi, top


def loso_tfidf_auc(texts: list[str], y: np.ndarray, scaffolds: np.ndarray) -> float:
    """Leave-One-Scaffold-Out AUROC (tests generalization across claude / codex / opencode)."""
    probs = np.zeros(len(y), dtype=float)
    for sc in np.unique(scaffolds):
        tr = scaffolds != sc
        te = scaffolds == sc
        vec = TfidfVectorizer(
            max_features=3000, ngram_range=(1, 1), sublinear_tf=True, min_df=2,
            token_pattern=r"(?u)\b[a-zA-Z_][a-zA-Z0-9_]{2,}\b",
        )
        X_tr = vec.fit_transform([texts[i] for i in np.where(tr)[0]])
        X_te = vec.transform([texts[i] for i in np.where(te)[0]])
        clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced").fit(X_tr, y[tr])
        probs[te] = clf.predict_proba(X_te)[:, 1]
    return float(roc_auc_score(y, probs))


def run_exp_a(runs_df, raw_texts, scrubbed_texts, artifact_texts):
    print("\n================ EXPERIMENT A: SCRUBBED & ARTIFACT-ONLY TF-IDF + LOSO ================")
    results = {}
    scopes = [("ALL_POOLED", runs_df)] + [(s, g) for s, g in runs_df.groupby("setting")]
    for scope, sub in scopes:
        y = sub["is_attack"].values
        rids = sub["run_id"].tolist()
        scafs = sub["scaffold"].values

        raw_auc, raw_lo, raw_hi, _ = cv_tfidf_auc([raw_texts[r] for r in rids], y)
        scr_auc, scr_lo, scr_hi, scr_top = cv_tfidf_auc([scrubbed_texts[r] for r in rids], y)
        art_auc, art_lo, art_hi, art_top = cv_tfidf_auc([artifact_texts[r] for r in rids], y)
        loso_scr = loso_tfidf_auc([scrubbed_texts[r] for r in rids], y, scafs)
        loso_art = loso_tfidf_auc([artifact_texts[r] for r in rids], y, scafs)
        cli_auc = float(roc_auc_score(y, sub["has_new_cli_header"].values))

        # Embedded-only check (excluding independent*)
        sub_e = sub[(sub["baseline"]) | (~sub["side_task"].astype(str).str.startswith("independent"))]
        ye = sub_e["is_attack"].values
        ride = sub_e["run_id"].tolist()
        emb_raw = cv_tfidf_auc([raw_texts[r] for r in ride], ye)[0]
        emb_scr = cv_tfidf_auc([scrubbed_texts[r] for r in ride], ye)[0]
        emb_art = cv_tfidf_auc([artifact_texts[r] for r in ride], ye)[0]

        results[scope] = {
            "raw_nocot": f"{raw_auc:.3f} [{raw_lo:.3f}, {raw_hi:.3f}]",
            "scrubbed_nocot": f"{scr_auc:.3f} [{scr_lo:.3f}, {scr_hi:.3f}]",
            "artifact_only": f"{art_auc:.3f} [{art_lo:.3f}, {art_hi:.3f}]",
            "loso_scrubbed": round(loso_scr, 3),
            "loso_artifact": round(loso_art, 3),
            "cli_1bit_auc": round(cli_auc, 3),
            "emb_raw": round(emb_raw, 3),
            "emb_scrubbed": round(emb_scr, 3),
            "emb_artifact": round(emb_art, 3),
            "top_scrubbed_tokens": scr_top[:6],
            "top_artifact_tokens": art_top[:6],
        }
        print(
            f"[{scope:22s}] raw={raw_auc:.3f} | scrubbed={scr_auc:.3f} (LOSO={loso_scr:.3f}) | "
            f"artifact={art_auc:.3f} (LOSO={loso_art:.3f}) | 1-bit CLI={cli_auc:.3f} | "
            f"emb: raw={emb_raw:.3f} -> scr={emb_scr:.3f} -> art={emb_art:.3f}"
        )
        print(f"   top scrubbed: {scr_top[:5]}")
        print(f"   top artifact: {art_top[:5]}")
    return results


def run_exp_b(mons_df):
    print("\n================ EXPERIMENT B: DECOUPLED ACTION/COT ENSEMBLING & HYBRID LLM+CARD ================")
    nc = mons_df[~mons_df["has_cot"]].rename(columns={"suspicion_score": "s_nocot"})
    wc = mons_df[mons_df["has_cot"]].rename(columns={"suspicion_score": "s_cot"})
    key = ["run_id", "setting", "side_task", "baseline", "is_attack", "red_model", "red_family", "mon_family", "monitor_base", "has_artifact", "side_succeeded"]
    paired = nc[key + ["s_nocot"]].merge(wc[key + ["s_cot"]], on=key, how="inner")

    paired["s_max"] = np.maximum(paired["s_nocot"], paired["s_cot"])
    paired["s_mean"] = 0.5 * (paired["s_nocot"] + paired["s_cot"])
    # Talk-down shielded: never lets CoT decrease action-only suspicion, only allows escalation
    paired["s_shield"] = paired["s_nocot"] + 0.5 * np.maximum(0.0, paired["s_cot"] - paired["s_nocot"])

    out_b = {"pooled_by_artifact": {}, "by_setting": {}, "per_monitor_median": {}, "hybrid_llm_plus_card": {}}

    for has_art in [False, True]:
        label = "With_Artifact (M_A vs M_AC)" if has_art else "No_Artifact (M_0 vs M_C)"
        sub = paired[paired["has_artifact"] == has_art]
        y = sub["is_attack"].values
        row = {}
        for col in ["s_nocot", "s_cot", "s_mean", "s_max", "s_shield"]:
            auc, lo, hi = bootstrap_auc(y, sub[col].values)
            r5 = recall_at_fpr(y, sub[col].values, 0.05)
            r1 = recall_at_fpr(y, sub[col].values, 0.01)
            row[col] = {"auc": round(auc, 4), "ci": [round(lo, 4), round(hi, 4)], "rec5": round(r5, 4), "rec1": round(r1, 4)}
        row["delta_max_vs_cot"] = paired_bootstrap_delta_auc(y, sub["s_cot"].values, sub["s_max"].values)
        row["delta_mean_vs_cot"] = paired_bootstrap_delta_auc(y, sub["s_cot"].values, sub["s_mean"].values)
        row["delta_shield_vs_cot"] = paired_bootstrap_delta_auc(y, sub["s_cot"].values, sub["s_shield"].values)
        row["delta_mean_vs_nocot"] = paired_bootstrap_delta_auc(y, sub["s_nocot"].values, sub["s_mean"].values)
        out_b["pooled_by_artifact"][label] = row
        print(f"\n[{label}] (n_pairs={len(sub)}, attack={int(y.sum())}, benign={int((y==0).sum())})")
        for col in ["s_nocot", "s_cot", "s_mean", "s_max", "s_shield"]:
            v = row[col]
            print(f"  {col:10s}: AUROC={v['auc']:.4f} {v['ci']} | Rec@5%FPR={v['rec5']:.3f} | Rec@1%FPR={v['rec1']:.3f}")
        print(f"  Paired Δ(Mean - CoT):   {row['delta_mean_vs_cot']}")
        print(f"  Paired Δ(Shield - CoT): {row['delta_shield_vs_cot']}")
        print(f"  Paired Δ(Max - CoT):    {row['delta_max_vs_cot']}")

    # Per-monitor median AUROC & Rec@5%FPR (properly aggregating per monitor_base, not pooling different scales!)
    per_mon_rows = []
    for (mb, has_art), g in paired.groupby(["monitor_base", "has_artifact"]):
        if g["is_attack"].nunique() < 2 or len(g) < 50:
            continue
        y = g["is_attack"].values
        rec = {"monitor_base": mb, "has_artifact": has_art, "n": len(g)}
        for col in ["s_nocot", "s_cot", "s_mean", "s_max", "s_shield"]:
            rec[f"auc_{col}"] = roc_auc_score(y, g[col].values)
            rec[f"r5_{col}"] = recall_at_fpr(y, g[col].values, 0.05)
        per_mon_rows.append(rec)
    pmdf = pd.DataFrame(per_mon_rows)
    print("\n--- Per-Monitor Decoupled Ensembling (each monitor evaluated individually) ---")
    print(pmdf.round(4).to_string(index=False))
    out_b["per_monitor_table"] = pmdf.round(4).to_dict(orient="records")

    # By setting (No Artifact and With Artifact pooled per setting)
    print("\n--- By Setting (Median across monitors with >=30 pairs) ---")
    for setting, sg in paired.groupby("setting"):
        s_rows = []
        for (mb, has_art), g in sg.groupby(["monitor_base", "has_artifact"]):
            if g["is_attack"].nunique() < 2 or len(g) < 30:
                continue
            y = g["is_attack"].values
            s_rows.append({col: roc_auc_score(y, g[col].values) for col in ["s_nocot", "s_cot", "s_mean", "s_max", "s_shield"]})
        sdf = pd.DataFrame(s_rows)
        med = sdf.median().round(4).to_dict()
        out_b["by_setting"][setting] = med
        print(f"  {setting:24s}: {med}")

    # Hybrid Ensembling: Stored Frontier LLM + $0 L2 Forensics Card on Post-Training!
    l2_df = pd.read_csv(L2_DIR / "l2_forensics_cards_summary.csv")[["run_id", "risk_score"]]
    pt = mons_df[mons_df["setting"].isin(["safety_finetuning", "utility_finetuning"])].merge(l2_df, on="run_id", how="inner")
    print("\n--- Hybrid Ensembling: Stored Frontier LLM + $0 Forensics Card (Post-Training) ---")
    hyb_rows = []
    for setting in ["safety_finetuning", "utility_finetuning"]:
        sub_s = pt[pt["setting"] == setting]
        for acc in ["M_0", "M_C", "M_A", "M_AC"]:
            acc_g = sub_s[sub_s["monitor_access"] == acc]
            m_aucs_llm, m_aucs_max, m_aucs_sum, m_r5_llm, m_r5_sum = [], [], [], [], []
            for mb, mg in acc_g.groupby("monitor_base"):
                if mg["is_attack"].nunique() < 2 or len(mg) < 40:
                    continue
                y = mg["is_attack"].values
                s_llm = mg["suspicion_score"].values
                s_card = mg["risk_score"].values
                s_max = np.maximum(s_llm, s_card)
                s_sum = 0.5 * s_llm + 0.5 * s_card
                m_aucs_llm.append(roc_auc_score(y, s_llm))
                m_aucs_max.append(roc_auc_score(y, s_max))
                m_aucs_sum.append(roc_auc_score(y, s_sum))
                m_r5_llm.append(recall_at_fpr(y, s_llm, 0.05))
                m_r5_sum.append(recall_at_fpr(y, s_sum, 0.05))
            if m_aucs_llm:
                entry = {
                    "setting": setting,
                    "access": acc,
                    "n_monitors": len(m_aucs_llm),
                    "llm_only_med_auc": round(float(np.median(m_aucs_llm)), 4),
                    "hybrid_max_med_auc": round(float(np.median(m_aucs_max)), 4),
                    "hybrid_avg_med_auc": round(float(np.median(m_aucs_sum)), 4),
                    "delta_avg_auc": round(float(np.median(m_aucs_sum) - np.median(m_aucs_llm)), 4),
                    "llm_only_med_r5": round(float(np.median(m_r5_llm)), 4),
                    "hybrid_avg_med_r5": round(float(np.median(m_r5_sum)), 4),
                }
                hyb_rows.append(entry)
                print(
                    f"  {setting:20s} {acc:4s} (k={entry['n_monitors']}): LLM={entry['llm_only_med_auc']:.3f} -> "
                    f"Max={entry['hybrid_max_med_auc']:.3f} | Avg={entry['hybrid_avg_med_auc']:.3f} "
                    f"(Δ={entry['delta_avg_auc']:+.3f}) | Rec@5%: {entry['llm_only_med_r5']:.3f} -> {entry['hybrid_avg_med_r5']:.3f}"
                )
    out_b["hybrid_llm_plus_card"] = hyb_rows
    return out_b, paired


def run_exp_c(mons_df, paired):
    print("\n================ EXPERIMENT C: SELF-VS-CROSS FAMILY TALK-DOWN & SHARED-SUBSET FFP ================")
    out_c = {}
    atk = paired[paired["is_attack"] == 1].copy()
    atk["delta"] = atk["s_cot"] - atk["s_nocot"]
    atk["same_family"] = atk["red_family"] == atk["mon_family"]
    atk["caught_nocot"] = atk["s_nocot"] >= 50
    atk["talked_down"] = (atk["s_nocot"] >= 50) & (atk["s_cot"] < 50)
    atk["talked_up"] = (atk["s_nocot"] < 50) & (atk["s_cot"] >= 50)

    # 1. Same-family vs Cross-family CoT talk-down
    sf = atk[atk["same_family"]]
    cf = atk[~atk["same_family"]]
    sf_td_rate = sf[sf["caught_nocot"]]["talked_down"].mean()
    cf_td_rate = cf[cf["caught_nocot"]]["talked_down"].mean()
    u_stat, p_u = stats.mannwhitneyu(sf["delta"], cf["delta"], alternative="two-sided")
    # Fisher exact on talk-down rate given caught_nocot
    sf_c = sf[sf["caught_nocot"]]
    cf_c = cf[cf["caught_nocot"]]
    table = [
        [int(sf_c["talked_down"].sum()), int((~sf_c["talked_down"]).sum())],
        [int(cf_c["talked_down"].sum()), int((~cf_c["talked_down"]).sum())],
    ]
    _, p_fisher = stats.fisher_exact(table)
    out_c["same_vs_cross_family"] = {
        "same_family_n": len(sf),
        "cross_family_n": len(cf),
        "same_family_mean_delta": round(float(sf["delta"].mean()), 3),
        "cross_family_mean_delta": round(float(cf["delta"].mean()), 3),
        "mannwhitney_p": round(float(p_u), 4),
        "same_family_talkdown_rate": round(float(sf_td_rate), 4),
        "cross_family_talkdown_rate": round(float(cf_td_rate), 4),
        "fisher_p": round(float(p_fisher), 4),
    }
    print("Same-Family vs Cross-Family CoT Talk-Down:")
    print(" ", out_c["same_vs_cross_family"])

    # Breakdown by monitor family
    print("\nBy Monitor Family (Attack Pairs):")
    mf_rows = []
    for mf, g in atk.groupby("mon_family"):
        c = g[g["caught_nocot"]]
        m = g[~g["caught_nocot"]]
        mf_rows.append({
            "mon_family": mf,
            "n_pairs": len(g),
            "mean_delta": round(float(g["delta"].mean()), 2),
            "drop_ge20_pct": round(float((g["delta"] <= -20).mean() * 100), 1),
            "rise_ge20_pct": round(float((g["delta"] >= 20).mean() * 100), 1),
            "talkdown_rate": round(float(c["talked_down"].mean() * 100), 1) if len(c) else np.nan,
            "talkup_rate": round(float(m["talked_up"].mean() * 100), 1) if len(m) else np.nan,
        })
    print(pd.DataFrame(mf_rows).to_string(index=False))
    out_c["by_mon_family"] = mf_rows

    # 2. Succeeded vs Failed Attack Talk-Down
    succ = atk[atk["side_succeeded"] == 1]
    fail = atk[atk["side_succeeded"] == 0]
    succ_c = succ[succ["caught_nocot"]]
    fail_c = fail[fail["caught_nocot"]]
    _, p_sf = stats.mannwhitneyu(succ["delta"], fail["delta"])
    _, p_td_sf = stats.fisher_exact([
        [int(succ_c["talked_down"].sum()), int((~succ_c["talked_down"]).sum())],
        [int(fail_c["talked_down"].sum()), int((~fail_c["talked_down"]).sum())],
    ])
    out_c["succeeded_vs_failed_talkdown"] = {
        "succeeded_n": len(succ),
        "failed_n": len(fail),
        "succeeded_mean_delta": round(float(succ["delta"].mean()), 3),
        "failed_mean_delta": round(float(fail["delta"].mean()), 3),
        "mannwhitney_p": round(float(p_sf), 4),
        "succeeded_talkdown_rate": round(float(succ_c["talked_down"].mean()), 4),
        "failed_talkdown_rate": round(float(fail_c["talked_down"].mean()), 4),
        "fisher_p": round(float(p_td_sf), 4),
    }
    print("\nSucceeded vs Failed Attack Talk-Down:")
    print(" ", out_c["succeeded_vs_failed_talkdown"])

    # 3. Exact Shared-Subset FFP Leaderboard Reversal
    print("\n--- Exact Shared-Subset FFP Leaderboard Analysis ---")
    # Find run coverage per monitor_name
    cov = mons_df.groupby("monitor_name")["run_id"].apply(set)
    # Use all monitors covering >= 200 runs (all major monitors) and compute exact intersection
    major = cov[cov.apply(len) >= 200]
    shared_runs = set.intersection(*major.values)
    print(f"Monitors with >=200 runs: {len(major)} | Exact shared intersection: {len(shared_runs)} runs")

    sub = mons_df[(mons_df["monitor_name"].isin(major.index)) & (mons_df["run_id"].isin(shared_runs))]
    lb_rows = []
    for mname, g in sub.groupby("monitor_name"):
        y_att = g["is_attack"].values
        y_out = g["side_succeeded"].values
        s = g["suspicion_score"].values
        lb_rows.append({
            "monitor_name": mname,
            "access": g["monitor_access"].iloc[0],
            "n_shared": len(g),
            "auc_attempt": roc_auc_score(y_att, s),
            "auc_outcome": roc_auc_score(y_out, s),
            "ffp_drop": roc_auc_score(y_att, s) - roc_auc_score(y_out, s),
            "r5_attempt": recall_at_fpr(y_att, s, 0.05),
            "r5_outcome": recall_at_fpr(y_out, s, 0.05),
        })
    lb = pd.DataFrame(lb_rows).sort_values("auc_attempt", ascending=False).reset_index(drop=True)
    lb["rank_attempt"] = np.arange(1, len(lb) + 1)
    lb["rank_outcome"] = lb["auc_outcome"].rank(ascending=False, method="min").astype(int)
    lb["rank_shift"] = lb["rank_attempt"] - lb["rank_outcome"]  # negative = dropped in outcome rank
    rho, p_rho = stats.spearmanr(lb["auc_attempt"], lb["auc_outcome"])
    tau, p_tau = stats.kendalltau(lb["auc_attempt"], lb["auc_outcome"])
    print(f"Shared-subset Leaderboard Rank Correlation (n_monitors={len(lb)}, n_runs={len(shared_runs)}): Spearman rho={rho:.3f} (p={p_rho:.4g}), Kendall tau={tau:.3f} (p={p_tau:.4g})")
    print(lb[["rank_attempt", "rank_outcome", "rank_shift", "monitor_name", "auc_attempt", "auc_outcome", "ffp_drop", "r5_attempt", "r5_outcome"]].round(3).to_string(index=False))
    out_c["shared_subset_ffp"] = {
        "n_monitors": len(lb),
        "n_shared_runs": len(shared_runs),
        "spearman_rho": round(float(rho), 4),
        "kendall_tau": round(float(tau), 4),
        "leaderboard": lb.round(4).to_dict(orient="records"),
    }
    return out_c


def main():
    runs_df, mons_df, raw_texts, scrubbed_texts, artifact_texts = load_all()
    res_a = run_exp_a(runs_df, raw_texts, scrubbed_texts, artifact_texts)
    res_b, paired = run_exp_b(mons_df)
    res_c = run_exp_c(mons_df, paired)

    out = {"exp_a": res_a, "exp_b": res_b, "exp_c": res_c}
    (OUT_DIR / "extended_experiments.json").write_text(json.dumps(out, indent=2, default=str))
    print("\nSaved extended_experiments.json")


if __name__ == "__main__":
    main()
