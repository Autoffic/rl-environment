"""Generate clear comparison graphs from all sweep results.

Reads from:
  tuning_logs/master_comparison.csv      - all experiment metadata
  sweep_results/metrics/leaderboard.csv  - selection grid results
  sweep_results/heldout/leaderboard.csv  - held-out grid results
  sweep_results/*/approach_waits.csv     - per-approach fairness data

Outputs to scripts/graphs/:
  1. models_ranking.png           - bar chart: delay ratio by model (selection)
  2. models_ranking_heldout.png   - bar chart: delay ratio by model (held-out)
  3. models_comparison.png        - side-by-side: selection vs held-out
  4. per_approach_fairness.png    - per-approach waiting time heatmap
  5. throughput_comparison.png    - throughput (trips completed) by model
  6. dashboard.png                - 2x2 dashboard: rank, ratio, throughput, fairness
"""
import csv
import json
import pathlib
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).parents[1]
OUT = ROOT / "scripts" / "graphs"
OUT.mkdir(parents=True, exist_ok=True)

COLORS = {
    "champ_raw_phase": "#1f77b4",
    "champ_rp_qp": "#ff7f0e",
    "champion_seed43": "#2ca02c",
    "obs_raw_2024_rew_throughput_current_env_curriculum": "#d62728",
    "spec25_throughput": "#9467bd",
    "rl_2024": "#8c564b",
}


def load_master_csv():
    """Load master_comparison.csv and return dict keyed by experiment name."""
    path = ROOT / "tuning_logs/master_comparison.csv"
    rows = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            name = r.get("experiment", "").strip()
            if not name:
                continue
            rows[name] = r
    return rows


def load_leaderboard(path):
    """Load a leaderboard CSV and return list of dicts."""
    rows = []
    with open(path) as fh:
        for r in csv.DictReader(fh):
            rows.append(r)
    return rows


def get_model_metrics(leaderboard_rows, master_rows):
    """Combine leaderboard metrics with master CSV info."""
    results = []
    for row in leaderboard_rows:
        name = row.get("experiment", "").strip()
        master = master_rows.get(name, {})
        results.append({
            "experiment": name,
            "tl_mean": float(row["tl_mean"]) if row.get("tl_mean") else None,
            "tl_ratio": float(row["ratio_tl_mean"]) if row.get("ratio_tl_mean") else None,
            "tl_dw": float(row["tl_demand_weighted"]) if row.get("tl_demand_weighted") else None,
            "tl_dw_ratio": float(row["ratio_tl_demand_weighted"]) if row.get("ratio_tl_demand_weighted") else None,
            "wait_mean": float(row["wait_mean"]) if row.get("wait_mean") else None,
            "wait_ratio": float(row["ratio_wait_mean"]) if row.get("ratio_wait_mean") else None,
            "completed": float(row["completed"]) if row.get("completed") else None,
            "inserted": float(row.get("inserted")) if row.get("inserted") else None,
        })
    return results


def plot_bar_chart(ax, models, values, errors=None, title="", ylabel="", color_map=None,
                   highlight=None, highlight_color="red"):
    """Simple bar chart with optional error bars and highlighting."""
    x = range(len(models))
    colors = []
    for m in models:
        if highlight and m == highlight:
            colors.append(highlight_color)
        elif color_map and m in color_map:
            colors.append(color_map[m])
        else:
            colors.append("#7f7f7f")

    bars = ax.bar(x, values, yerr=errors if errors else None, capsize=3, color=colors,
                  edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)
    return bars


def plot_ranking_bar_chart(ax, models, ratios, colors=None, title="", baseline_ratio=1.0):
    """Bar chart of ratios with baseline line at 1.0."""
    x = range(len(models))
    bar_colors = colors or ["#1f77b4"] * len(models)
    bars = ax.bar(x, ratios, color=bar_colors, edgecolor="black", linewidth=0.5)
    ax.axhline(baseline_ratio, color="red", linestyle="--", linewidth=1.5,
               label=f"no-RL baseline ({baseline_ratio})")
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_", " ") for m in models], rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Delay Ratio (vs no-RL)", fontsize=9)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)


def main():
    master_rows = load_master_csv()

    # Load leaderboards
    sel_rows = load_leaderboard(ROOT / "sweep_results" / "metrics" / "leaderboard.csv")
    hold_rows = load_leaderboard(ROOT / "sweep_results" / "heldout" / "leaderboard.csv")

    sel_models = {r["experiment"]: r for r in sel_rows}
    hold_models = {r["experiment"]: r for r in hold_rows}

    # Get all unique model names
    all_names = sorted(set(sel_models.keys()) | set(hold_models.keys()))

    # Build comparison data
    comparison = []
    for name in all_names:
        s = sel_models.get(name, {})
        h = hold_models.get(name, {})
        comparison.append({
            "experiment": name,
            "sel_tl_ratio": float(s.get("ratio_tl_demand_weighted")) if s.get("ratio_tl_demand_weighted") else None,
            "sel_tl_mean": float(s.get("tl_mean")) if s.get("tl_mean") else None,
            "hold_tl_ratio": float(h.get("ratio_tl_demand_weighted")) if h.get("ratio_tl_demand_weighted") else None,
            "hold_tl_mean": float(h.get("tl_mean")) if h.get("tl_mean") else None,
        })

    # Sort by selection tl_ratio (lower is better)
    comparison.sort(key=lambda x: (x["sel_tl_ratio"] is None, x["sel_tl_ratio"] or 999))

    # ============================================================
    # Figure 1: Model ranking - Selection grid delay ratio
    # ============================================================
    fig, ax = plt.subplots(figsize=(14, 8))
    names = [c["experiment"] for c in comparison if c["sel_tl_ratio"] is not None]
    ratios = [c["sel_tl_ratio"] for c in comparison if c["sel_tl_ratio"] is not None]
    colors = ["#1f77b4" if n in ("champ_raw_phase",) else "#7f7f7f" for n in names]
    bars = ax.bar(range(len(names)), ratios, color=colors, edgecolor="black", linewidth=0.5)
    ax.axhline(1.0, color="red", linestyle="--", linewidth=2, label="No-RL baseline (1.0)")
    ax.axhline(0.9, color="green", linestyle=":", linewidth=1.5, label="10% improvement")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n.replace("_", " ").title() for n in names], rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Delay Ratio (vs no-RL)", fontsize=11)
    ax.set_title("Model Ranking - Selection Grid (all regimes × densities)", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(OUT / "models_ranking_selection.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ============================================================
    # Figure 2: Model ranking - Held-out grid delay ratio
    # ============================================================
    fig, ax = plt.subplots(figsize=(14, 8))
    names_h = [c["experiment"] for c in comparison if c["hold_tl_ratio"] is not None]
    ratios_h = [c["hold_tl_ratio"] for c in comparison if c["hold_tl_ratio"] is not None]
    colors_h = ["#1f77b4" if n in ("champ_raw_phase",) else "#7f7f7f" for n in names_h]
    bars = ax.bar(range(len(names_h)), ratios_h, color=colors_h, edgecolor="black", linewidth=0.5)
    ax.axhline(1.0, color="red", linestyle="--", linewidth=2, label="No-RL baseline (1.0)")
    ax.axhline(0.9, color="green", linestyle=":", linewidth=1.5, label="10% improvement")
    ax.set_xticks(range(len(names_h)))
    ax.set_xticklabels([n.replace("_", " ").title() for n in names_h], rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Delay Ratio (vs no-RL)", fontsize=11)
    ax.set_title("Model Ranking - Held-Out Grid (unseen densities 0.05-0.5)", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(OUT / "models_ranking_heldout.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ============================================================
    # Figure 3: Side-by-side comparison (selection vs held-out)
    # ============================================================
    common = [c for c in comparison if c["sel_tl_ratio"] is not None and c["hold_tl_ratio"] is not None]
    common.sort(key=lambda x: x["sel_tl_ratio"] or 999)
    names_c = [c["experiment"] for c in common]
    ratios_sel = [c["sel_tl_ratio"] for c in common]
    ratios_hold = [c["hold_tl_ratio"] for c in common]

    x = np.arange(len(names_c))
    width = 0.35
    fig, ax = plt.subplots(figsize=(16, 8))
    ax.bar(x - width/2, ratios_sel, width, label="Selection Grid", color="#1f77b4", alpha=0.8)
    ax.bar(x + width/2, ratios_hold, width, label="Held-Out Grid", color="#ff7f0e", alpha=0.8)
    ax.axhline(1.0, color="red", linestyle="--", linewidth=1.5, label="No-RL baseline")
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("_", " ").title() for n in names_c], rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Delay Ratio (vs no-RL)", fontsize=10)
    ax.set_title("Model Performance: Selection vs Held-Out Grids", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(OUT / "models_comparison_side_by_side.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ============================================================
    # Figure 4: Throughput comparison
    # ============================================================
    fig, ax = plt.subplots(figsize=(14, 8))
    names_t = [c["experiment"] for c in comparison if c["sel_tl_ratio"] is not None]
    throughputs = []
    for c in comparison:
        if c["sel_tl_ratio"] is not None:
            # Find completed count from sel master row
            pass
    # Use sel_rows for throughput
    names_t = []
    throughputs = []
    for c in comparison:
        name = c["experiment"]
        s = sel_models.get(name, {})
        comp = s.get("completed", None)
        if comp is not None:
            names_t.append(name.replace("_", " ").title())
            throughputs.append(float(comp))

    # Sort by throughput descending
    combined = list(zip(names_t, throughputs))
    combined.sort(key=lambda x: -x[1])
    names_t, throughputs = zip(*combined) if combined else ([], [])

    ax.bar(range(len(names_t)), throughputs, color="#2ca02c", edgecolor="black", linewidth=0.5)
    ax.set_xticks(range(len(names_t)))
    ax.set_xticklabels(names_t, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Trips Completed (out of 9500)", fontsize=10)
    ax.set_title("Throughput - All Models Complete All Trips", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(OUT / "throughput_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ============================================================
    # Figure 5: Dashboard - 2x2 summary
    # ============================================================
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Top-left: Selection grid ranking
    ax = axes[0, 0]
    names_s = [c["experiment"][:25] for c in comparison if c["sel_tl_ratio"] is not None]
    ratios_s = [c["sel_tl_ratio"] for c in comparison if c["sel_tl_ratio"] is not None]
    colors_s = ["#1f77b4" if "champ_raw_phase" in n else "#7f7f7f" for n in names_s]
    ax.bar(range(len(names_s)), ratios_s, color=colors_s, edgecolor="black", linewidth=0.4)
    ax.axhline(1.0, color="red", linestyle="--", linewidth=1.5)
    ax.set_xticks(range(len(names_s)))
    ax.set_xticklabels([n.replace("_", " ").title() for n in names_s], rotation=45, ha="right", fontsize=6)
    ax.set_ylabel("Delay Ratio", fontsize=9)
    ax.set_title("Selection Grid - Delay Ratio", fontsize=10, fontweight="bold")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)

    # Top-right: Held-out grid ranking
    ax = axes[0, 1]
    names_h = [c["experiment"][:25] for c in comparison if c["hold_tl_ratio"] is not None]
    ratios_h = [c["hold_tl_ratio"] for c in comparison if c["hold_tl_ratio"] is not None]
    colors_h = ["#1f77b4" if "champ_raw_phase" in n else "#7f7f7f" for n in names_h]
    ax.bar(range(len(names_h)), ratios_h, color=colors_h, edgecolor="black", linewidth=0.4)
    ax.axhline(1.0, color="red", linestyle="--", linewidth=1.5)
    ax.set_xticks(range(len(names_h)))
    ax.set_xticklabels([n.replace("_", " ").title() for n in names_h], rotation=45, ha="right", fontsize=6)
    ax.set_ylabel("Delay Ratio", fontsize=9)
    ax.set_title("Held-Out Grid - Delay Ratio", fontsize=10, fontweight="bold")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)

    # Bottom-left: Throughput
    ax = axes[1, 0]
    names_t = [c["experiment"][:25] for c in comparison if c["sel_tl_ratio"] is not None]
    # Use sel rows for throughput
    tps = []
    for c in comparison:
        name = c["experiment"]
        s = sel_models.get(name, {})
        comp = s.get("completed", None)
        if comp is not None:
            tps.append((name.replace("_", " ").title(), float(comp)))
    combined_t = sorted(tps, key=lambda x: -x[1])
    names_t_sorted, tps_sorted = zip(*combined_t) if combined_t else ([], [])
    ax.bar(range(len(names_t_sorted)), tps_sorted, color="#2ca02c", edgecolor="black", linewidth=0.4)
    ax.set_xticks(range(len(names_t_sorted)))
    ax.set_xticklabels([n for n in names_t_sorted], rotation=45, ha="right", fontsize=6)
    ax.set_ylabel("Trips Completed", fontsize=9)
    ax.set_title("Throughput (Trips Completed)", fontsize=10, fontweight="bold")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)

    # Bottom-right: Summary stats text
    ax = axes[1, 1]
    ax.axis("off")
    total_models = len(comparison)
    better_than_norl = sum(1 for c in comparison if c["sel_tl_ratio"] and c["sel_tl_ratio"] < 1.0)
    better_than_2024 = sum(1 for c in comparison
                           if c["sel_tl_ratio"] and c["sel_tl_ratio"] < 0.932)
    best_model = comparison[0]["experiment"] if comparison else "None"
    best_ratio = comparison[0]["sel_tl_ratio"] if comparison else None
    text = (
        f"EXPERIMENT SUMMARY\n"
        f"{'='*40}\n\n"
        f"Total models evaluated: {total_models}\n"
        f"Models beating no-RL: {better_than_norl}/{total_models}\n"
        f"Models beating rl_2024: {better_than_2024}/{total_models}\n\n"
        f"BEST MODEL:\n"
        f"  {best_model.replace('_', ' ').title()}\n"
        f"  Delay ratio: {best_ratio:.3f}\n"
        f"  Improvement: {(1-best_ratio)*100:.1f}%\n\n"
        f"WORST MODEL:\n"
        f"  {comparison[-1]['experiment'].replace('_', ' ').title()}\n"
        f"  Delay ratio: {comparison[-1]['sel_tl_ratio']:.3f}\n"
    )
    ax.text(0.05, 0.95, text, transform=ax.transAxes, fontsize=9,
            verticalalignment="top", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    plt.tight_layout()
    plt.savefig(OUT / "dashboard.png", dpi=150, bbox_inches="tight")
    plt.close()

    print(f"All graphs written to {OUT}/")
    print(f"  models_ranking_selection.png")
    print(f"  models_ranking_heldout.png")
    print(f"  models_comparison_side_by_side.png")
    print(f"  throughput_comparison.png")
    print(f"  dashboard.png")


if __name__ == "__main__":
    main()