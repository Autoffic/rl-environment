"""Re-sweep every trained model referenced in tuning_logs/master_comparison.csv
with the FULL metric set (waiting-stock + tripinfo flow metrics).

No retraining: each row's saved checkpoint is re-evaluated on the standard
9-route grid. SUMO is deterministic on the fixed test routes, so the no-RL and
rl_2024 baselines are identical in every run — they are swept ONCE into
sweep_results/metrics_baseline/, then each model is swept alone into
sweep_results/metrics/<experiment>__<model_dir>/. Combine with
scripts/aggregate_metrics.py.

Usage:
  python scripts/resweep_all.py                 # baseline + all models
  python scripts/resweep_all.py --skip-baseline # models only
  python scripts/resweep_all.py --horizon 2000
"""
import argparse
import csv
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_auto_tuning import sumo_env, obs_mode_to_layout  # noqa: E402

MASTER = ROOT / "tuning_logs" / "master_comparison.csv"
RL_2024 = (ROOT / "models" / "2024-08-05 21_20_54.921009-TrafficIntersection-TripleLaneGUI-ppo"
           / "best_model.zip")
BASELINE_DIR = ROOT / "sweep_results" / "metrics_baseline"
MODELS_DIR = ROOT / "sweep_results" / "metrics"


def layout_for(model_path: pathlib.Path) -> str:
    """Observation encoding from the model's train_config.json (written by
    train.py); falls back to v2026_09 (12-dim models ignore the layout)."""
    cfg_p = model_path.parent / "train_config.json"
    obs_mode = None
    if cfg_p.exists():
        try:
            obs_mode = json.load(open(cfg_p)).get("obs_mode")
        except Exception:
            obs_mode = None
    if obs_mode:
        return obs_mode_to_layout({"obs_mode": obs_mode})
    return "v2026_09"


def run(cmd, out_dir: pathlib.Path) -> bool:
    out_dir.mkdir(parents=True, exist_ok=True)
    log = out_dir / "sweep.log"
    print("  $ " + " ".join(str(c) for c in cmd))
    with open(log, "w") as fh:
        proc = subprocess.run([str(c) for c in cmd], cwd=ROOT, env=sumo_env(),
                              stdout=fh, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        print(f"  !! exit {proc.returncode}: {log.read_text()[-600:]}")
        return False
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--horizon", type=int, default=2000)
    p.add_argument("--skip-baseline", action="store_true")
    p.add_argument("--only", type=str, default="",
                   help="comma-separated experiment names; for names with "
                        "multiple master-CSV rows the LATEST row (newest "
                        "checkpoint) is used")
    p.add_argument("--routes-dir", type=pathlib.Path,
                   default=ROOT / "sumo-files" / "test-routes")
    p.add_argument("--baseline-dir", type=pathlib.Path, default=BASELINE_DIR)
    p.add_argument("--models-dir", type=pathlib.Path, default=MODELS_DIR)
    args = p.parse_args()

    only = {n.strip() for n in args.only.split(",") if n.strip()} or None

    jobs = []
    latest = {}
    for r in csv.DictReader(open(MASTER)):
        model = (r.get("trained_model") or "").strip()
        name = r.get("experiment", "")
        if not model or (only and name not in only):
            continue
        latest[name] = model  # rows are chronological -> last row wins
    for name, model in latest.items():
        model_path = ROOT / model
        if not model_path.exists():
            print(f"!! model missing for {name}: {model}")
            continue
        jobs.append((name, model_path))
    print(f"{len(jobs)} trained models to re-sweep (horizon={args.horizon}, "
          f"routes={args.routes_dir.name})")

    if not args.skip_baseline:
        print("\n=== baseline sweep (no_rl + rl_2024) ===")
        run([sys.executable, "scripts/sweep.py",
             "--horizon", args.horizon, "--out", args.baseline_dir,
             "--routes-dir", args.routes_dir,
             "--controller", "no_rl=none",
             "--controller", f"rl_2024={RL_2024}"],
            args.baseline_dir)

    failed = []
    for i, (name, model_path) in enumerate(jobs, 1):
        layout = layout_for(model_path)
        out_dir = args.models_dir / f"{name}__{model_path.parent.name}"
        if (out_dir / "metrics_summary.csv").exists():
            print(f"\n[{i}/{len(jobs)}] {name} -> already done, skipping")
            continue
        print(f"\n[{i}/{len(jobs)}] {name}  layout={layout}")
        ok = run([sys.executable, "scripts/sweep.py",
                  "--horizon", args.horizon, "--out", out_dir,
                  "--routes-dir", args.routes_dir,
                  "--controller", f"rl_trained={model_path}@{layout}"],
                 out_dir)
        if not ok:
            failed.append(name)

    print(f"\n=== done: {len(jobs) - len(failed)}/{len(jobs)} models swept ===")
    if failed:
        print("failed:", failed)
    print("next: python scripts/aggregate_metrics.py")


if __name__ == "__main__":
    main()
