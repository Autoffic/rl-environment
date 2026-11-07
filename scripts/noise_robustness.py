"""Detector-noise robustness study for the top validated configurations.

Real deployment reads observations from video object detection, whose counts
are noisy. This re-sweeps the top checkpoints on BOTH grids with multiplicative
detection noise (sigma) on the count-derived observation features, and writes a
summary comparing each model's delay ratio vs no-RL at sigma = 0 / 0.15 / 0.3.

Usage:
  python scripts/noise_robustness.py                    # full study (~4 h)
  python scripts/noise_robustness.py --sigmas 0.15      # single level
  python scripts/noise_robustness.py --grids heldout    # subset
"""
import argparse
import csv
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from resweep_all import layout_for, run, MASTER, RL_2024  # noqa: E402

OUT_ROOT = ROOT / "sweep_results" / "noise"

# models under study: the held-out validated top cluster + the spec25
# contrast (its halting-based features may be more noise-sensitive)
MODELS = ["champ_raw_phase", "champ_queue_pressure", "spec25_throughput"]
GRIDS = {
    "selection": ROOT / "sumo-files" / "test-routes",
    "heldout": ROOT / "sumo-files" / "heldout-routes",
}


def latest_model(name: str) -> pathlib.Path | None:
    model = None
    for r in csv.DictReader(open(MASTER)):
        if r.get("experiment") == name and (r.get("trained_model") or "").strip():
            model = r["trained_model"].strip()  # chronological -> last wins
    return (ROOT / model) if model else None


def tl_ratio_vs_norl(out_dir: pathlib.Path) -> float | None:
    summary = out_dir / "metrics_summary.csv"
    if not summary.exists():
        return None
    rows = {r["controller"]: r for r in csv.DictReader(open(summary))}
    try:
        return float(rows["rl_trained"]["tl_mean"]) / float(rows["no_rl"]["tl_mean"])
    except (KeyError, ValueError, ZeroDivisionError):
        return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--horizon", type=int, default=2000)
    p.add_argument("--sigmas", type=str, default="0.15,0.3")
    p.add_argument("--grids", type=str, default=",".join(GRIDS))
    args = p.parse_args()

    sigmas = [float(s) for s in args.sigmas.split(",") if s.strip()]
    grids = [g.strip() for g in args.grids.split(",") if g.strip()]

    models = []
    for name in MODELS:
        mp = latest_model(name)
        if mp is None:
            print(f"!! no model found for {name}, skipping")
            continue
        models.append((name, mp, layout_for(mp)))
    print(f"{len(models)} models x {len(sigmas)} sigmas x {len(grids)} grids")

    # sigma = 0 references from the earlier leaderboards
    ref = {}
    for grid in grids:
        lb = ROOT / "sweep_results" / ("metrics" if grid == "selection" else "heldout") / "leaderboard.csv"
        if lb.exists():
            for r in csv.DictReader(open(lb)):
                key = (grid, r["experiment"])
                v = r.get("ratio_tl_mean", "")
                if v:
                    ref[key] = float(v)
            if "rl_2024" in ref.get("__cols__", {}) or True:
                pass

    results = []
    for grid in grids:
        routes_dir = GRIDS[grid]
        for sigma in sigmas:
            for name, model_path, layout in models:
                out_dir = OUT_ROOT / grid / f"s{sigma}" / name
                if (out_dir / "metrics_summary.csv").exists():
                    print(f"\n[{grid} s{sigma}] {name}: done, skipping")
                else:
                    print(f"\n[{grid} s{sigma}] {name}  layout={layout}", flush=True)
                    ok = run(
                        [sys.executable, "scripts/sweep.py",
                         "--horizon", args.horizon, "--out", out_dir,
                         "--routes-dir", routes_dir,
                         "--obs-noise", sigma,
                         "--controller", "no_rl=none",
                         "--controller", f"rl_2024={RL_2024}",
                         "--controller", f"rl_trained={model_path}@{layout}"],
                        out_dir,
                    )
                    if not ok:
                        print(f"  !! sweep failed for {name}")
                        continue
                ratio = tl_ratio_vs_norl(out_dir)
                results.append((grid, sigma, name, ratio))

    # summary
    summary_path = OUT_ROOT / "noise_summary.csv"
    with open(summary_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["grid", "model", "sigma", "tl_ratio_vs_norl", "tl_ratio_sigma0", "delta"])
        for grid, sigma, name, ratio in results:
            base = ref.get((grid, name))
            w.writerow([grid, name, sigma,
                        f"{ratio:.3f}" if ratio else "",
                        f"{base:.3f}" if base is not None else "",
                        f"{ratio - base:+.3f}" if (ratio and base is not None) else ""])
    print(f"\nwrote {summary_path}")
    print(f"{'grid':10s} {'model':24s} {'sigma':>6s} {'tl_ratio':>9s} {'sigma0':>7s} {'delta':>7s}")
    for grid, sigma, name, ratio in results:
        base = ref.get((grid, name))
        print(f"{grid:10s} {name:24s} {sigma:>6} {ratio if ratio else float('nan'):>9.3f} "
              f"{base if base is not None else float('nan'):>7.3f} "
              f"{(ratio - base) if (ratio and base is not None) else float('nan'):>+7.3f}")


if __name__ == "__main__":
    main()
