"""Automated experiment runner: train -> sweep -> log to master CSV.

Reads configs.json, builds the experiment grid (Cartesian product of the
selected observation / reward / environment variants + any extra one-off
experiments), then for each experiment:

  1. trains a fresh PPO model via scripts/train.py (all knobs are CLI flags)
  2. locates the saved best/last model under models/
  3. sweeps it against the no-RL fixed cycle and the 2024 baseline via
     scripts/sweep.py (waiting time + green-duration stats + plot)
  4. appends a summary row to tuning_logs/master_comparison.csv via
     scripts/log_to_master.py

Every experiment gets a distinguishable folder:

  experiments/<experiment_name>/<YYYYmmdd-HHMMSS>/
      config.json    exact merged knobs used for this run
      train.log      full training stdout/stderr
      sweep.log      full sweep stdout/stderr
      sweep/         results.csv, green_duration.csv, sweep_plot.png

Usage:
  python scripts/run_auto_tuning.py                     # full grid
  python scripts/run_auto_tuning.py --only obs_obs14_no_elapsed_rew_aug18_env_curriculum
  python scripts/run_auto_tuning.py --skip-train        # re-sweep existing models
  python scripts/run_auto_tuning.py --dry-run           # print planned commands
  python scripts/run_auto_tuning.py --smoke             # tiny end-to-end test
"""
import argparse
import itertools
import json
import os
import pathlib
import subprocess
import sys
import time
from datetime import datetime

ROOT = pathlib.Path(__file__).parents[1]
MASTER = ROOT / "tuning_logs" / "master_comparison.csv"

# train() kwargs that don't map 1:1 onto CLI flag names
FLAG_OVERRIDES = {
    "total_timesteps": "timesteps",
    "base_seed": "seed",
}
# flags that are store_true (pass --<flag> to disable; absence = enabled)
NEGATED_FLAGS = {
    "generate_new_route_files": "no-generate-routes",
    "use_vecnormalize": "no-vecnormalize",
}


def sumo_env() -> dict:
    """Environment for subprocesses (SUMO_HOME, libsumo), like setup.sh."""
    env = dict(os.environ)
    if "SUMO_HOME" not in env or not env["SUMO_HOME"]:
        # locate the venv's sumo package directly (handles lib/ and lib64/)
        try:
            import sumo  # noqa: F401
            env["SUMO_HOME"] = str(pathlib.Path(sumo.__file__).parent)
        except ImportError:
            venv = pathlib.Path(sys.executable).resolve().parents[1]
            candidates = sorted(
                list(venv.glob("lib/python3.*/site-packages/sumo"))
                + list(venv.glob("lib64/python3.*/site-packages/sumo"))
            )
            if candidates:
                env["SUMO_HOME"] = str(candidates[-1])
    env.setdefault("LIBSUMO_AS_TRACI", "1")
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("MKL_NUM_THREADS", "2")
    return env


def load_config(path: pathlib.Path) -> dict:
    with open(path) as fh:
        return json.load(fh)


def build_experiments(cfg: dict) -> list[dict]:
    """Expand the matrix + extra experiments into a flat list."""
    defaults = cfg["defaults"]
    matrix = cfg.get("experiments", {}).get("matrix", {})
    variant_groups = []
    for axis, preset_names in matrix.items():
        key = {
            "observation": "observation_variants",
            "reward": "reward_variants",
            "environment": "env_variants",
        }[axis]
        variants = cfg[key]
        for name in preset_names:
            if name not in variants:
                raise SystemExit(f"matrix references unknown {axis} variant {name!r}")
        variant_groups.append(
            (axis, [(name, variants[name]) for name in preset_names])
        )

    experiments = []
    if variant_groups:
        for combo in itertools.product(*[g[1] for g in variant_groups]):
            axes = {g[0]: name for g, (name, _) in zip(variant_groups, combo)}
            overrides = {}
            sources = {}
            for (axis, _), (name, patch) in zip(variant_groups, combo):
                overrides.update(patch)
                sources[axis] = name
            name = "obs_{observation}_rew_{reward}_env_{environment}".format(**axes)
            experiments.append({"name": name, "overrides": overrides, "sources": sources})

    for extra in cfg.get("experiments", {}).get("extras", []):
        experiments.append({
            "name": extra["name"],
            "overrides": dict(extra.get("overrides", {})),
            "sources": {"extra": extra["name"]},
        })
    return experiments


def merged_knobs(cfg: dict, exp: dict) -> dict:
    knobs = dict(cfg["defaults"])
    knobs.update(exp["overrides"])
    # run-shape knobs: experiment overrides win, run section is the fallback
    run = dict(cfg["run_shape"])
    if "train_timesteps" in knobs:
        knobs["total_timesteps"] = knobs.pop("train_timesteps")
    else:
        knobs["total_timesteps"] = run["train_timesteps"]
    if "sumo_horizon" not in knobs:
        knobs["sumo_horizon"] = run.get("sumo_horizon", 20000)
    if "eval_timesteps" not in knobs:
        knobs["eval_timesteps"] = run.get("eval_timesteps", 1000)
    if "eval_episodes" not in knobs:
        knobs["eval_episodes"] = run.get("eval_episodes", 20)
    if "base_seed" not in knobs:
        knobs["base_seed"] = run.get("seed")
    return knobs


def knob_to_flags(knobs: dict) -> list[str]:
    flags = []
    for key, value in knobs.items():
        if key.startswith("_"):
            continue  # metadata fields like _desc are not train.py flags
        if value is None:
            continue  # None = "use the train.py default", never a CLI value
        if key in FLAG_OVERRIDES:
            flags += [f"--{FLAG_OVERRIDES[key]}", str(value)]
        elif key in NEGATED_FLAGS:
            if not value:
                flags.append(f"--{NEGATED_FLAGS[key]}")
        elif isinstance(value, bool):
            flags.append(f"--{key.replace('_', '-')}" if value else f"--no-{key.replace('_', '-')}")
        else:
            flags += [f"--{key.replace('_', '-')}", str(value)]
    return flags


def find_model(tag: str) -> pathlib.Path | None:
    """Newest models/*-<tag> dir; prefer best_model.zip, then last_timestep.zip."""
    candidates = sorted(
        (ROOT / "models").glob(f"*-{tag}"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for d in candidates:
        for name in ("best_model.zip", "last_timestep.zip", "exit_before_finished.zip"):
            f = d / name
            if f.exists():
                return f
    return candidates[0] if candidates else None


def run(cmd: list[str], log_path: pathlib.Path | None, dry: bool) -> bool:
    printable = " ".join(str(c) for c in cmd)
    print(f"  $ {printable}", flush=True)
    if dry:
        return True
    if log_path is not None:
        with open(log_path, "w") as fh:
            proc = subprocess.run(
                cmd, cwd=ROOT, env=sumo_env(),
                stdout=fh, stderr=subprocess.STDOUT, text=True,
            )
        if proc.returncode != 0:
            tail = log_path.read_text()[-2000:]
            print(f"  !! exit {proc.returncode}, last log lines:\n{tail}")
            return False
        return True
    proc = subprocess.run(cmd, cwd=ROOT, env=sumo_env())
    return proc.returncode == 0


def changed_axes(exp: dict, knobs: dict, defaults: dict) -> list[str]:
    """Which axes actually differ from defaults (for the master-CSV stage)."""
    axes = []
    for axis, preset in exp["sources"].items():
        patch = exp["overrides"]
        # list the axis only if its patch actually changed a default value
        if any(defaults.get(k) != v for k, v in patch.items()):
            axes.append(preset)
    return axes or ["default"]


def describe_changes(axis: str, variants_cfg: dict, exp: dict) -> str:
    key = {
        "observation": "observation_variants",
        "reward": "reward_variants",
        "environment": "env_variants",
    }.get(axis)
    if key is None:
        return "none"
    patch = variants_cfg.get(key, {}).get(exp["sources"].get(axis, ""), {})
    return json.dumps(patch) if patch else "none"


def obs_mode_to_layout(knobs: dict) -> str:
    """Observation encoding traffic.py must use at inference for this model."""
    mode = knobs.get("obs_mode")
    if mode is None:
        mode = ("fraction_total_phase_elapsed" if knobs.get("include_elapsed_green")
                else "fraction_total_phase")
    if mode == "spec25":
        return "spec25"
    if mode.startswith("fraction"):
        return "v2026_09"
    return "v2026_08"  # raw* layouts (raw 12-dim models ignore the layout anyway)


def main():
    p = argparse.ArgumentParser(description="Run the automated tuning grid.")
    p.add_argument("--config", type=pathlib.Path, default=ROOT / "configs.json")
    p.add_argument("--only", type=str, default="",
                   help="comma-separated experiment names to run (default: all)")
    p.add_argument("--skip-train", action="store_true",
                   help="don't train; sweep the newest existing model per experiment")
    p.add_argument("--smoke", action="store_true",
                   help="tiny end-to-end run (2k steps, horizon 600) to test plumbing")
    p.add_argument("--dry-run", action="store_true",
                   help="print the planned commands without running them")
    p.add_argument("--no-log-master", action="store_true",
                   help="skip appending to tuning_logs/master_comparison.csv")
    p.add_argument("--resume", action="store_true",
                   help="skip experiments marked done by a previous run "
                        "(marker: experiments/<name>/DONE); re-run the same "
                        "command after a failure to continue where it stopped")
    args = p.parse_args()

    cfg = load_config(args.config)
    run_shape = dict(cfg["run_shape"])
    if args.smoke:
        # tiny end-to-end plumbing test: 1 PPO update, 1 eval, 1 route swept
        run_shape.update(train_timesteps=512, sumo_horizon=600,
                         eval_timesteps=300, eval_episodes=2, sweep_horizon=600)
        cfg["run_shape"] = run_shape
        cfg.setdefault("defaults", {}).update(
            n_train_envs=2, n_eval_envs=1, n_steps=256, batch_size=64,
        )
        cfg.setdefault("sweep", {})["regimes"] = ["uniform"]
        cfg.setdefault("sweep", {})["densities"] = [0.2]

    experiments = build_experiments(cfg)
    if args.only:
        wanted = {n.strip() for n in args.only.split(",")}
        experiments = [e for e in experiments if e["name"] in wanted]
        missing = wanted - {e["name"] for e in experiments}
        if missing:
            raise SystemExit(f"unknown experiment(s): {sorted(missing)}")

    print(f"{len(experiments)} experiment(s) planned:")
    for e in experiments:
        print(f"  - {e['name']}  ({e['sources']})")
    print(flush=True)

    results = {}
    for i, exp in enumerate(experiments, 1):
        name = exp["name"]
        done_marker = ROOT / "experiments" / name / "DONE"
        if args.resume and done_marker.exists() and not args.dry_run:
            print(f"\n=== [{i}/{len(experiments)}] {name} -> already done, skipping "
                  f"({done_marker.relative_to(ROOT)})", flush=True)
            results[name] = "skipped (done)"
            continue
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        exp_dir = ROOT / "experiments" / name / stamp
        print(f"\n=== [{i}/{len(experiments)}] {name} -> {exp_dir.relative_to(ROOT)}", flush=True)
        if not args.dry_run:
            exp_dir.mkdir(parents=True, exist_ok=True)

        knobs = merged_knobs(cfg, exp)
        if not args.dry_run:
            (exp_dir / "config.json").write_text(json.dumps(
                {"experiment": name, "sources": exp["sources"], "knobs": knobs},
                indent=2,
            ))

        # ---------------- 1. train ----------------
        model_path = None if args.dry_run else find_model(name)
        if args.skip_train:
            model_path = find_model(name)
            if model_path is None:
                print("  !! no existing model found for --skip-train, skipping")
                results[name] = "no-model"
                continue
            print(f"  reusing {model_path.relative_to(ROOT)}")
        else:
            train_cmd = [sys.executable, "scripts/train.py", "--tag", name] + knob_to_flags(knobs)
            ok = run(train_cmd, exp_dir / "train.log", args.dry_run)
            if not ok:
                results[name] = "train-failed"
                continue
            model_path = None if args.dry_run else find_model(name)
            if model_path is None:
                print("  !! training produced no model zip, skipping sweep")
                results[name] = "no-model"
                continue
            print(f"  model: {model_path.relative_to(ROOT)}")

        # ---------------- 2. sweep ----------------
        sweep_cfg = cfg["sweep"]
        sweep_out = exp_dir / "sweep"
        sweep_cmd = [sys.executable, "scripts/sweep.py",
                     "--horizon", str(sweep_cfg["horizon"]),
                     "--out", str(sweep_out)]
        if sweep_cfg.get("regimes"):
            sweep_cmd += ["--regimes", ",".join(sweep_cfg["regimes"])]
        if sweep_cfg.get("densities"):
            sweep_cmd += ["--densities", ",".join(str(d) for d in sweep_cfg["densities"])]
        for cname, cpath in sweep_cfg["baseline_controllers"].items():
            sweep_cmd += ["--controller", f"{cname}={cpath}"]
        sweep_cmd += ["--controller",
                      f"rl_trained={model_path}@{obs_mode_to_layout(knobs)}"]
        if not run(sweep_cmd, exp_dir / "sweep.log", args.dry_run):
            results[name] = "sweep-failed"
            continue

        # ---------------- 3. log to master ----------------
        if args.no_log_master or args.dry_run:
            results[name] = "ok (master log skipped)"
            continue
        master_cmd = [sys.executable, "scripts/log_to_master.py",
                      "--results", str(sweep_out / "results.csv"),
                      "--experiment", name,
                      "--stage", "|".join(changed_axes(exp, knobs, cfg["defaults"])),
                      "--obs-change", describe_changes("observation", cfg, exp),
                      "--reward-change", describe_changes("reward", cfg, exp),
                      "--env-change", describe_changes("environment", cfg, exp),
                      "--trained-model", str(model_path.relative_to(ROOT)),
                      "--note", f"auto run {stamp}; overrides={json.dumps(exp['overrides'])}"]
        if run(master_cmd, None, args.dry_run):
            results[name] = "ok"
        else:
            results[name] = "log-failed"
            continue
        if not args.dry_run:
            done_marker.parent.mkdir(parents=True, exist_ok=True)
            done_marker.write_text(f"{stamp}\n")

    print("\n=== summary ===")
    for name, status in results.items():
        print(f"  {name}: {status}")
    if not args.dry_run and MASTER.exists():
        import csv
        with open(MASTER) as fh:
            rows = list(csv.DictReader(fh))
        print(f"\nmaster CSV now has {len(rows)} experiment rows; last 3:")
        for r in rows[-3:]:
            print(f"  {r['timestamp']}  {r['experiment']}  avg: {r.get('avg_wait_per_controller','')}")


if __name__ == "__main__":
    main()
