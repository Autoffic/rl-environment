"""Append a summary row of a sweep run to the master comparison CSV.

Usage:
  python scripts/log_to_master.py \
      --results sweep_results/latest_vs_2024/results.csv \
      --stage baseline \
      --experiment latest_vs_2024 \
      --note "2024 best vs latest, horizon=2000"

Reads the sweep results.csv, computes avg waiting per controller and
ratios vs the first controller (base), and appends one row to
tuning_logs/master_comparison.csv (creating it with a header if missing).
"""
import argparse
import csv
import datetime
import pathlib

ROOT = pathlib.Path(__file__).parents[1]
MASTER = ROOT / "tuning_logs" / "master_comparison.csv"

HEADER = [
    "timestamp", "stage", "experiment", "base_model", "trained_model",
    "observation_change", "reward_change", "env_change", "notes",
    "avg_wait_base", "avg_wait_per_controller", "avg_ratio_per_controller",
    "worst_regime_for_trained", "best_regime_for_trained", "kept_or_not",
]


def main():
    p = argparse.ArgumentParser(description="Append sweep summary to master CSV.")
    p.add_argument("--results", type=pathlib.Path, required=True,
                   help="path to a sweep results.csv")
    p.add_argument("--stage", type=str, default="", help="baseline|observation|reward|environment")
    p.add_argument("--experiment", type=str, default="", help="short experiment name")
    p.add_argument("--base-model", type=str, default="", help="base/reference model name")
    p.add_argument("--trained-model", type=str, default="", help="trained model name")
    p.add_argument("--obs-change", type=str, default="none")
    p.add_argument("--reward-change", type=str, default="none")
    p.add_argument("--env-change", type=str, default="none")
    p.add_argument("--note", type=str, default="")
    p.add_argument("--kept", type=str, default="", help="kept|discarded|empty for pending")
    args = p.parse_args()

    with open(args.results) as fh:
        rows = list(csv.DictReader(fh))

    controllers = [c for c in rows[0].keys()
                   if c not in ("regime", "density") and not c.startswith("ratio_")]
    base = controllers[0]

    # average waiting per controller across all regimes/densities
    sums = {c: 0.0 for c in controllers}
    counts = {c: 0 for c in controllers}
    for r in rows:
        for c in controllers:
            v = r.get(c, "")
            if v:
                sums[c] += float(v)
                counts[c] += 1
    avg = {c: (sums[c] / counts[c]) if counts[c] else float("nan") for c in controllers}

    # per-controller avg ratio vs base (mean of per-row ratios where both present)
    ratio_sums = {c: 0.0 for c in controllers}
    ratio_counts = {c: 0 for c in controllers}
    for r in rows:
        bv = r.get(base, "")
        if not bv:
            continue
        for c in controllers:
            if c == base:
                continue
            v = r.get(c, "")
            if v:
                ratio_sums[c] += float(v) / float(bv)
                ratio_counts[c] += 1
    avg_ratio = {c: (ratio_sums[c] / ratio_counts[c]) if ratio_counts[c] else float("nan")
                 for c in controllers if c != base}

    # best/worst regime for the last (trained) controller vs base
    trained = controllers[-1] if len(controllers) > 1 else base
    per_regime = {}
    for r in rows:
        bv, tv = r.get(base, ""), r.get(trained, "")
        if bv and tv:
            per_regime.setdefault(r["regime"], []).append(float(tv) / float(bv))
    regime_avg = {k: sum(v) / len(v) for k, v in per_regime.items()}
    best_regime = min(regime_avg, key=regime_avg.get) if regime_avg else ""
    worst_regime = max(regime_avg, key=regime_avg.get) if regime_avg else ""

    MASTER.parent.mkdir(parents=True, exist_ok=True)
    new_file = not MASTER.exists()
    with open(MASTER, "a", newline="") as fh:
        w = csv.writer(fh)
        if new_file:
            w.writerow(HEADER)
        w.writerow([
            datetime.datetime.now().isoformat(timespec="seconds"),
            args.stage, args.experiment, args.base_model, args.trained_model,
            args.obs_change, args.reward_change, args.env_change, args.note,
            f"{avg[base]:.2f}",
            ";".join(f"{c}={avg[c]:.2f}" for c in controllers),
            ";".join(f"{c}={avg_ratio[c]:.3f}" for c in avg_ratio),
            worst_regime, best_regime, args.kept,
        ])

    print(f"appended summary of {args.results} to {MASTER}")
    print(f"  avg wait: " + ", ".join(f"{c}={avg[c]:.1f}" for c in controllers))
    print(f"  avg ratio vs {base}: " + ", ".join(f"{c}={avg_ratio[c]:.3f}" for c in avg_ratio))


if __name__ == "__main__":
    main()
