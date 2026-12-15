"""Analyse statistique, test de Wilcoxon, tableaux et graphiques pour S8.

Usage :
  python -m experiments.analyze
  python -m experiments.analyze --input experiments/results/results.csv
"""
import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

PIPELINES = ("naive", "equivalent", "agentic")
LABELS = {"naive": "Classique Naïf", "equivalent": "Classique Équivalent", "agentic": "Agentique"}
FAULT_SCENARIOS = ("S-corrompu", "S-dégradé", "S-biaisé")


def _as_bool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().isin(("true", "1", "yes"))


def compute_wilcoxon(df: pd.DataFrame, pipe_a: str, pipe_b: str) -> dict[str, Any]:
    """Test de Wilcoxon sur échantillons appariés (temps total hors LLM)."""
    base = df[df["llm_mode"] == "none"]
    a = base[base["pipeline"] == pipe_a].set_index(["dataset", "scenario", "repetition"])["duration_s"]
    b = base[base["pipeline"] == pipe_b].set_index(["dataset", "scenario", "repetition"])["duration_s"]
    joined = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    if len(joined) == 0:
        return {"n": 0, "statistic": None, "p_value": None}
    diffs = joined["a"].to_numpy(dtype=float) - joined["b"].to_numpy(dtype=float)
    if np.allclose(diffs, 0.0):
        return {"n": int(len(joined)), "statistic": 0.0, "p_value": 1.0}
    stat, p = wilcoxon(joined["a"], joined["b"])
    return {"n": int(len(joined)), "statistic": round(float(stat), 4), "p_value": float(p)}


def summarize(df: pd.DataFrame) -> dict[str, Any]:
    df = df.copy()
    df["issue_detected"] = _as_bool(df["issue_detected"])
    df["false_positive"] = _as_bool(df["false_positive"])
    df["duration_s"] = pd.to_numeric(df["duration_s"], errors="coerce")
    df["primary_value"] = pd.to_numeric(df["primary_value"], errors="coerce")
    df["traceability_pct"] = pd.to_numeric(df["traceability_pct"], errors="coerce").fillna(0.0)
    df["total_tokens"] = pd.to_numeric(df["total_tokens"], errors="coerce").fillna(0.0)

    ctrl = df[(df["llm_mode"] == "none") & (df["scenario"] != "S-naturel")]
    per_cell = []
    for (pipe, dataset, scenario), g in ctrl.groupby(["pipeline", "dataset", "scenario"], sort=False):
        n = len(g)
        detected = int(g["issue_detected"].sum())
        per_cell.append({
            "pipeline": pipe,
            "dataset": dataset,
            "scenario": scenario,
            "n": n,
            "duration_mean_s": round(float(g["duration_s"].mean()), 4),
            "duration_std_s": round(float(g["duration_s"].std(ddof=0)), 4),
            "detected_count": detected,
            "detection_pct": round(100.0 * detected / n, 1) if n else 0.0,
            "false_positives": int(g["false_positive"].sum()),
            "metric_std": round(float(g["primary_value"].std(ddof=0)), 6) if g["primary_value"].notna().sum() > 1 else 0.0,
            "unique_hashes": int(g["dataset_hash"].replace("", np.nan).dropna().nunique()),
            "traceability_pct": round(float(g["traceability_pct"].mean()), 1),
        })

    per_pipeline: dict[str, Any] = {}
    for pipe in PIPELINES:
        sub = ctrl[ctrl["pipeline"] == pipe]
        faults = sub[sub["scenario"].isin(FAULT_SCENARIOS)]
        nom = sub[sub["scenario"] == "S-nominal"]
        cold = sub[sub["cache_mode"] == "cold"]["duration_s"]
        warm = sub[sub["cache_mode"] == "warm"]["duration_s"]
        groq = df[(df["pipeline"] == pipe) & (df["llm_mode"] == "groq")]

        n_faults = len(faults)
        det_faults = int(faults["issue_detected"].sum())
        per_pipeline[pipe] = {
            "cold_mean_s": round(float(cold.mean()), 4) if len(cold) else None,
            "cold_std_s": round(float(cold.std(ddof=0)), 4) if len(cold) else None,
            "warm_mean_s": round(float(warm.mean()), 4) if len(warm) else None,
            "warm_std_s": round(float(warm.std(ddof=0)), 4) if len(warm) else None,
            "detection_pct": round(100.0 * det_faults / n_faults, 1) if n_faults else 0.0,
            "detection_raw": f"{det_faults}/{n_faults}",
            "false_positives": int(nom["false_positive"].sum()),
            "repro_metric_std_max": max(
                (c["metric_std"] for c in per_cell if c["pipeline"] == pipe),
                default=0.0,
            ),
            "traceability_pct": round(float(sub["traceability_pct"].mean()), 1) if len(sub) else 0.0,
            "human_interventions_mean": round(float(sub["human_interventions"].mean()), 2) if len(sub) else 0.0,
            "groq_tokens_mean": round(float(groq["total_tokens"].mean()), 1) if len(groq) else 0.0,
            "groq_llm_s_mean": round(float(groq["llm_duration_s"].mean()), 4) if len(groq) else 0.0,
        }

    return {
        "per_cell": per_cell,
        "per_pipeline": per_pipeline,
        "wilcoxon_agentic_vs_naive": compute_wilcoxon(df, "agentic", "naive"),
        "wilcoxon_agentic_vs_equivalent": compute_wilcoxon(df, "agentic", "equivalent"),
    }


def _fmt_mean_std(mean: float | None, std: float | None) -> str:
    if mean is None:
        return "n/a"
    return f"{mean:.3f} ± {std:.3f}"


def render_markdown(summary: dict[str, Any]) -> str:
    pp = summary["per_pipeline"]
    lines = [
        "## Synthèse comparative (S8)",
        "",
        "| Métrique | Classique Naïf | Classique Équivalent | Agentique |",
        "|---|---|---|---|",
        "| Temps total — à froid (s) | " + " | ".join(_fmt_mean_std(pp[p]["cold_mean_s"], pp[p]["cold_std_s"]) for p in PIPELINES) + " |",
        "| Temps total — à chaud (s) | " + " | ".join(_fmt_mean_std(pp[p]["warm_mean_s"], pp[p]["warm_std_s"]) for p in PIPELINES) + " |",
        "| Erreurs détectées (%) | " + " | ".join(f"{pp[p]['detection_pct']} % ({pp[p]['detection_raw']})" for p in PIPELINES) + " |",
        "| Faux positifs (S-nominal) | " + " | ".join(str(pp[p]["false_positives"]) for p in PIPELINES) + " |",
        "| Reproductibilité (écart-type max) | " + " | ".join(f"{pp[p]['repro_metric_std_max']:.6f}" for p in PIPELINES) + " |",
        "| Traçabilité (%) | " + " | ".join(f"{pp[p]['traceability_pct']} %" for p in PIPELINES) + " |",
        "| Intervention humaine (moy.) | " + " | ".join(str(pp[p]["human_interventions_mean"]) for p in PIPELINES) + " |",
        "| Coût Groq (tokens moy.) | 0 | 0 | " + f"{pp['agentic']['groq_tokens_mean']} ({pp['agentic']['groq_llm_s_mean']} s)" + " |",
        "",
        "### Tests de Wilcoxon (temps appariés, hors LLM)",
        f"- Agentique vs Naïf : {summary['wilcoxon_agentic_vs_naive']}",
        f"- Agentique vs Équivalent : {summary['wilcoxon_agentic_vs_equivalent']}",
        "",
        "### Détail par (pipeline, dataset, scénario)",
        "| Pipeline | Dataset | Scénario | N | Temps (s) | Détectées | Faux positifs | Écart-type métrique |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for c in summary["per_cell"]:
        lines.append(
            f"| {LABELS[c['pipeline']]} | {c['dataset']} | {c['scenario']} | {c['n']} | "
            f"{c['duration_mean_s']:.3f} ± {c['duration_std_s']:.3f} | "
            f"{c['detection_pct']} % ({c['detected_count']}/{c['n']}) | {c['false_positives']} | {c['metric_std']:.6f} |"
        )
    return "\n".join(lines) + "\n"


def generate_figures(df: pd.DataFrame, summary: dict[str, Any], fig_dir: Path) -> list[Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    cells = pd.DataFrame(summary["per_cell"])
    if cells.empty:
        return created

    # 1. Temps moyen par scénario et pipeline
    fig, ax = plt.subplots(figsize=(9, 4.5))
    scenarios = list(dict.fromkeys(cells["dataset"] + " / " + cells["scenario"]))
    x = np.arange(len(scenarios))
    width = 0.25
    for idx, pipe in enumerate(PIPELINES):
        sub = cells[cells["pipeline"] == pipe].copy()
        sub["label"] = sub["dataset"] + " / " + sub["scenario"]
        sub = sub.set_index("label").reindex(scenarios)
        ax.bar(x + (idx - 1) * width, sub["duration_mean_s"], width, yerr=sub["duration_std_s"], label=LABELS[pipe], capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, rotation=20, ha="right")
    ax.set_ylabel("Temps (s)")
    ax.set_title("Temps d'exécution moyen par scénario (hors LLM)")
    ax.legend()
    fig.tight_layout()
    p1 = fig_dir / "duration_comparison.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    created.append(p1)

    # 2. Taux de détection sur les scénarios de défaillance
    fault_cells = cells[cells["scenario"].isin(FAULT_SCENARIOS)]
    if not fault_cells.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        f_labels = list(dict.fromkeys(fault_cells["dataset"] + " / " + fault_cells["scenario"]))
        xf = np.arange(len(f_labels))
        for idx, pipe in enumerate(PIPELINES):
            sub = fault_cells[fault_cells["pipeline"] == pipe].copy()
            sub["label"] = sub["dataset"] + " / " + sub["scenario"]
            sub = sub.set_index("label").reindex(f_labels)
            ax.bar(xf + (idx - 1) * width, sub["detection_pct"], width, label=LABELS[pipe])
        ax.set_xticks(xf)
        ax.set_xticklabels(f_labels, rotation=15, ha="right")
        ax.set_ylim(0, 110)
        ax.set_ylabel("Détection (%)")
        ax.set_title("Taux de détection par scénario de défaillance")
        ax.legend()
        fig.tight_layout()
        p2 = fig_dir / "detection_by_scenario.png"
        fig.savefig(p2, dpi=150)
        plt.close(fig)
        created.append(p2)

    # 3. Traçabilité et temps froid vs chaud
    pp = summary["per_pipeline"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.8))
    names = [LABELS[p] for p in PIPELINES]
    ax1.bar(names, [pp[p]["traceability_pct"] for p in PIPELINES], color=["#9aa0a6", "#5f6368", "#1a73e8"])
    ax1.set_ylim(0, 110)
    ax1.set_ylabel("Traçabilité (%)")
    ax1.set_title("Traçabilité des décisions")
    ax1.tick_params(axis="x", rotation=15)

    xp = np.arange(len(PIPELINES))
    cold_vals = [pp[p]["cold_mean_s"] or 0.0 for p in PIPELINES]
    warm_vals = [pp[p]["warm_mean_s"] or 0.0 for p in PIPELINES]
    ax2.bar(xp - 0.18, cold_vals, 0.35, label="À froid (cold)")
    ax2.bar(xp + 0.18, warm_vals, 0.35, label="À chaud (warm)")
    ax2.set_xticks(xp)
    ax2.set_xticklabels(names, rotation=15)
    ax2.set_ylabel("Temps (s)")
    ax2.set_title("Impact du cache dataset")
    ax2.legend()
    fig.tight_layout()
    p3 = fig_dir / "traceability_and_cache.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    created.append(p3)

    return created


def analyze_file(csv_path: str | Path = "experiments/results/results.csv") -> dict[str, Any]:
    csv_path = Path(csv_path)
    out_dir = csv_path.parent
    df = pd.read_csv(csv_path)
    summary = summarize(df)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "summary_table.md").write_text(render_markdown(summary), encoding="utf-8")
    figures = generate_figures(df, summary, out_dir / "figures")
    return {"summary": summary, "figures": [str(p) for p in figures]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyse statistique et graphiques S8")
    parser.add_argument("--input", default="experiments/results/results.csv")
    args = parser.parse_args()
    out = analyze_file(args.input)
    print(f"Analyse générée : {Path(args.input).parent / 'summary_table.md'} ({len(out['figures'])} graphiques)")


if __name__ == "__main__":
    main()
