"""Join the re-sweep metric summaries into one honest leaderboard.

Reads sweep_results/metrics_baseline/metrics_summary.csv (no_rl + rl_2024)
and every sweep_results/metrics/<experiment>__<model>/metrics_summary.csv,
computes per-metric ratios vs no_rl, and writes
sweep_results/metrics/leaderboard.csv sorted by demand-weighted timeLoss
ratio (the flow-based, per-vehicle, survivorship-free metric).

Usage:
  python scripts/aggregate_metrics.py [--metric timeloss_dw]
"""
import argparse
import csv
import pathlib

ROOT = pathlib.Path(__file__).parents[1]
BASELINE = ROOT / "sweep_results" / "metrics_baseline" / "metrics_summary.csv"
MODELS_DIR = ROOT / "sweep_results" / "metrics"

METRICS = ["wait_mean", "tl_mean", "tl_comp_mean", "tw_mean",
           "wait_demand_weighted", "tl_demand_weighted"]


def read_summary(path: pathlib.Path) -> dict:
    with open(path) as fh:
        return {r["controller"]: r for r in csv.DictReader(fh)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--metric", type=str, default="tl_demand_weighted",
                   choices=METRICS,
                   help="metric used to sort the leaderboard "
                        "(default: demand-weighted timeLoss over ALL inserted vehicles)")
    p.add_argument("--baseline", type=pathlib.Path, default=BASELINE)
    p.add_argument("--models-dir", type=pathlib.Path, default=MODELS_DIR)
    p.add_argument("--out", type=pathlib.Path, default=None)
    args = p.parse_args()

    base = read_summary(args.baseline)
    norl = base["no_rl"]
    rl2024 = base.get("rl_2024", {})

    rows = []
    for model_dir in sorted(args.models_dir.iterdir()):
        summary = model_dir / "metrics_summary.csv"
        if not summary.exists():
            continue
        summ = read_summary(summary)
        rl = summ.get("rl_trained")
        if not rl:
            continue
        row = {
            "experiment": model_dir.name.split("__")[0],
            "model_dir": model_dir.name.split("__", 1)[1],
            "completed": rl["completed_total"],
        }
        for m in METRICS:
            try:
                base_v = float(norl[m])
                rl_v = float(rl[m])
            except (ValueError, KeyError):
                row[f"ratio_{m}"] = ""
                row[m] = ""
                continue
            row[m] = f"{rl_v:.2f}"
            row[f"ratio_{m}"] = f"{rl_v / base_v:.3f}" if base_v > 0 else ""
        # rl_2024 reference ratios
        if rl2024:
            for m in ("tl_mean", "tl_demand_weighted"):
                try:
                    row[f"rl2024_ratio_{m}"] = f"{float(rl2024[m]) / float(norl[m]):.3f}"
                except (ValueError, KeyError):
                    row[f"rl2024_ratio_{m}"] = ""
        rows.append(row)

    rows.sort(key=lambda r: float(r[f"ratio_{args.metric}"] or 9e9))

    out = args.out if args.out is not None else args.models_dir / "leaderboard.csv"
    if rows:
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    print(f"leaderboard ({len(rows)} models), sorted by {args.metric} "
          f"(ratio vs no_rl; <1 = better than fixed cycle)\n")
    print(f"{'experiment':34s} {'tl/veh':>7s} {'ratio':>6s} {'wait':>7s} {'ratio':>6s} "
          f"{'compl':>6s} {'ins':>6s}")
    for r in rows:
        print(f"{r['experiment']:34s} {r['tl_mean']:>7s} {r['ratio_tl_mean']:>6s} "
              f"{r['wait_mean']:>7s} {r['ratio_wait_mean']:>6s} "
              f"{r['completed']:>6s} {r.get('inserted', ''):>6s}")
    if rl2024:
        print(f"\nrl_2024 reference: "
              f"timeLoss/veh={float(rl2024['tl_mean']):.2f} "
              f"ratio={float(rl2024['tl_mean']) / float(norl['tl_mean']):.3f}, "
              f"wait={float(rl2024['wait_mean']):.2f} "
              f"ratio={float(rl2024['wait_mean']) / float(norl['wait_mean']):.3f}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
