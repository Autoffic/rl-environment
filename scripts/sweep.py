"""Sweep: no-RL (fixed cycle) vs RL models across the test route grid.

For every (regime, density) route, simulate with:
  - no-RL  (SUMO's auto-rotating fixed cycle)
  - RL-2026 (current best new model)
  - RL-2024 (known 2024 baseline)
and record mean waiting time per action. Then plot:
  row 1: mean waiting vs density
  row 2: RL/no-RL ratio (1.0 = parity, <1 = RL better)

Usage:
  python scripts/sweep.py [--horizon 2000] [--out <dir>]
"""
import csv
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
os.environ.setdefault(
    "SUMO_HOME",
    "/home/bishal/Programming/.venv/lib/python3.11/site-packages/sumo",
)

import contextlib
import io
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).parents[1]
LOGGING_OUTPUT = ROOT / "logging_outputs"
MODELS_PATH = ROOT / "models"

NEW_MODEL = str(
    (MODELS_PATH / "2026-09-19 20_58_34.563767-TrafficIntersection-TripleLaneGUI-ppo" / "best_model.zip").resolve()
)
OLD_MODEL = str(
    (MODELS_PATH / "2024-08-05 21_20_54.921009-TrafficIntersection-TripleLaneGUI-ppo" / "best_model.zip").resolve()
)

REGIMES = ["uniform", "optimal", "very_optimal"]
DENSITIES = [0.1, 0.2, 0.4]

HORIZON = 2000


def parse_tripinfo(path):
    """Parse a SUMO tripinfo XML (written with write-unfinished).

    Returns (tl_all, tw_all, tl_comp, tw_comp, dur_comp, completed, inserted):
      tl_all / tw_all  - mean timeLoss / waitingTime over ALL inserted vehicles
                         (unfinished included -> cheat-proof, no survivorship)
      tl_comp / tw_comp / dur_comp - means over completed trips only
      completed / inserted         - throughput counts
    """
    import xml.etree.ElementTree as ET

    tl_all, tw_all = [], []
    tl_c, tw_c, dur_c = [], [], []
    try:
        tree = ET.parse(path)
    except (FileNotFoundError, ET.ParseError):
        return None, None, None, None, None, 0, 0
    inserted = completed = 0
    for trip in tree.getroot().iter("tripinfo"):
        tl = float(trip.get("timeLoss", 0.0))
        tw = float(trip.get("waitingTime", 0.0))
        tl_all.append(tl)
        tw_all.append(tw)
        inserted += 1
        if trip.get("arrival") != "-1":
            completed += 1
            tl_c.append(tl)
            tw_c.append(tw)
            dur_c.append(float(trip.get("duration", 0.0)))
    if inserted == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0
    mean = lambda xs: sum(xs) / len(xs) if xs else 0.0
    return (mean(tl_all), mean(tw_all), mean(tl_c), mean(tw_c),
            mean(dur_c), completed, inserted)


def run_one(tag, use_rl, route_path, model_path=None, horizon=HORIZON,
            obs_layout="v2026_09", obs_noise=0.0, seed=None,
            no_rl_variant=None):
    import traffic as tr

    tr.OBS_LAYOUT = obs_layout
    tr.OBS_NOISE = obs_noise
    tr.NO_RL_VARIANT = no_rl_variant
    tr.LOG_WAITING_TIME = True
    tr.use_gui = False
    tr.CONVERT_LOG_TO_CSV = False
    tr.GENERATE_CUSTOM_ROUTE = False

    uid = f"{tag}-{int(time.time()*1000)}"
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        tr.start_logging(
            use_rl=use_rl,
            log_to_file=True,
            convert_file_to_csv=False,
            nogui=True,
            unique_identifier=uid,
            log_percentage_vehicle_passing=False,
            total_timesteps=horizon,
            traffic_intersection_type="triple",
            model_path=model_path,
            route_file_path=route_path,
            seed=seed,
            no_rl_variant=no_rl_variant,
        )

    prefix = "rl" if use_rl else "no-rl"
    csv_path = LOGGING_OUTPUT / f"log-output-{prefix}-{uid}.waiting-time.csv"
    waits = []
    try:
        with open(csv_path) as fh:
            r = csv.reader(fh)
            next(r)
            waits = [float(row[1]) for row in r if row]
    except FileNotFoundError:
        print(f"  !! missing output for {tag} ({prefix})")
    finally:
        if csv_path.exists():
            csv_path.unlink()

    max_green, switches = None, None
    green_path = LOGGING_OUTPUT / f"log-output-{prefix}-{uid}.green-duration.csv"
    try:
        with open(green_path) as fh:
            r = csv.reader(fh)
            next(r)
            max_green = [0.0] * 4
            switches = [0] * 4
            for row in r:
                if row:
                    p = int(row[0])
                    max_green[p] = float(row[1])
                    switches[p] = int(row[2])
    except FileNotFoundError:
        print(f"  !! missing green-duration output for {tag} ({prefix})")
    finally:
        if green_path.exists():
            green_path.unlink()

    # flow-based metrics from tripinfo (per-vehicle, survivorship-free)
    tl_all, tw_all, tl_c, tw_c, dur_c, completed, inserted = parse_tripinfo(
        LOGGING_OUTPUT / f"log-output-{prefix}-{uid}.tripinfo.xml"
    )
    tripinfo_path = LOGGING_OUTPUT / f"log-output-{prefix}-{uid}.tripinfo.xml"
    if tripinfo_path.exists():
        tripinfo_path.unlink()

    # per-approach waiting time for fairness metrics
    approach_waits = {}
    approach_path = LOGGING_OUTPUT / f"log-output-{prefix}-{uid}.approach-wait.csv"
    try:
        with open(approach_path) as fh:
            r = csv.reader(fh)
            next(r)  # header
            for row in r:
                if row:
                    approach_waits[row[0]] = {
                        "mean_wait": float(row[1]),
                        "max_wait": float(row[2]),
                    }
    except FileNotFoundError:
        pass
    finally:
        if approach_path.exists():
            approach_path.unlink()

    return {
        "wait": (sum(waits) / len(waits)) if waits else None,
        "max_green": max_green,
        "switches": switches,
        "tl_mean": tl_all,          # mean timeLoss over ALL inserted vehicles
        "tw_mean": tw_all,          # mean waitingTime over ALL inserted vehicles
        "tl_comp_mean": tl_c,       # mean timeLoss, completed trips only
        "tw_comp_mean": tw_c,       # mean waitingTime, completed trips only
        "dur_mean": dur_c,          # mean travel time, completed trips only
        "completed": completed,     # throughput: trips finished in horizon
        "inserted": inserted,       # total vehicles that entered the network
        "approach_waits": approach_waits,   # per-approach {W/N/E/S: {mean_wait, max_wait}}
    }


def aggregate_results(seed_results):
    """Aggregate results from multiple seeds: mean ± std for each metric."""
    if not seed_results:
        return None

    keys = seed_results[0].keys()
    aggregated = {}
    for key in keys:
        vals = [r[key] for r in seed_results if r.get(key) is not None]
        if not vals:
            aggregated[key] = None
            continue
        if key == "approach_waits":
            # Aggregate per-approach metrics across seeds
            approach_agg = {}
            for approach in ["W", "N", "E", "S"]:
                approach_vals = [r.get(approach, {}) for r in vals if r.get(approach)]
                if approach_vals:
                    mean_waits = [a.get("mean_wait", 0) for a in approach_vals]
                    max_waits = [a.get("max_wait", 0) for a in approach_vals]
                    approach_agg[approach] = {
                        "mean_wait_mean": sum(mean_waits) / len(mean_waits),
                        "mean_wait_std": (
                            statistics.stdev(mean_waits) if len(mean_waits) > 1 else 0.0
                        ),
                        "max_wait_mean": sum(max_waits) / len(max_waits),
                        "max_wait_std": (
                            statistics.stdev(max_waits) if len(max_waits) > 1 else 0.0
                        ),
                    }
                else:
                    approach_agg[approach] = {
                        "mean_wait_mean": 0.0,
                        "mean_wait_std": 0.0,
                        "max_wait_mean": 0.0,
                        "max_wait_std": 0.0,
                    }
            aggregated[key] = approach_agg
        elif isinstance(vals[0], (int, float)):
            aggregated[key] = {
                "mean": sum(vals) / len(vals),
                "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
            }
        else:
            aggregated[key] = vals[0]
    return aggregated


def parse_args():
    import argparse

    p = argparse.ArgumentParser(
        description="Sweep controllers (no-RL + any number of RL models) across the test route grid."
    )
    p.add_argument("--horizon", type=int, default=HORIZON)
    p.add_argument("--out", type=pathlib.Path, default=ROOT / "sweep_results")
    p.add_argument(
        "--controller",
        action="append",
        metavar="NAME=SPEC",
        help=(
            "controller to include, repeatable. SPEC is 'none' for the fixed-cycle "
            "no-RL baseline, or a model path optionally followed by '@layout' "
            "(v2026_08|v2026_09) to override the observation encoding for that "
            "model, e.g. --controller rl_2024='models/.../best_model.zip'. "
            "The FIRST controller is the ratio base."
        ),
    )
    p.add_argument(
        "--new-model",
        type=str,
        default=None,
        help="shorthand: adds controller rl_2026=<path> (legacy flag)",
    )
    p.add_argument(
        "--obs-noise",
        type=float,
        default=0.0,
        help="sigma of multiplicative detection noise on the count-derived "
             "observation features of all RL controllers (0 = exact counts)",
    )
    p.add_argument(
        "--obs-layout",
        choices=["v2026_08", "v2026_09", "spec25"],
        default="v2026_09",
        help="default observation encoding for controllers without an explicit @layout",
    )
    p.add_argument(
        "--routes-dir",
        type=pathlib.Path,
        default=ROOT / "sumo-files" / "test-routes",
        help="directory holding <regime>-<density>.rou.xml files (use a held-out set for validation)",
    )
    p.add_argument(
        "--regimes",
        type=str,
        default=",".join(REGIMES),
        help="comma-separated subset of regimes to sweep",
    )
    p.add_argument(
        "--densities",
        type=str,
        default=None,
        help="comma-separated densities to sweep; default: auto-detect from "
             "--routes-dir (works for both the standard and held-out grids)",
    )
    p.add_argument(
        "--seeds",
        type=int,
        default=1,
        help="number of random seeds to run per (regime, density, controller); "
             "results are averaged with std deviation",
    )
    p.add_argument(
        "--no-rl-variants",
        action="store_true",
        default=False,
        help="include no-RL baseline variants: fixed_30, fixed_60, fixed_90, "
             "fixed_120 (fixed cycle), actuated (SUMO actuated control), "
             "max_pressure (pressure-based), longest_queue (queue-based)",
    )
    return p.parse_args()


def parse_controllers(args):
    """Build the ordered {name: (model_path_or_None, obs_layout)} controller map."""
    controllers = []
    if args.controller:
        for spec in args.controller:
            name, _, value = spec.partition("=")
            if not name or not value:
                raise SystemExit(f"bad --controller spec: {spec!r} (want NAME=SPEC)")
            if value.lower() == "none":
                controllers.append((name, None, "v2026_09"))
                continue
            path, _, layout = value.rpartition("@")
            if not path:  # no @layout suffix
                path, layout = value, args.obs_layout
            if layout and layout not in ("v2026_08", "v2026_09", "spec25"):
                raise SystemExit(f"bad obs layout in {spec!r}: {layout}")
            controllers.append((name, str(pathlib.Path(path).resolve()), layout or args.obs_layout))
    else:
        # legacy default grid: no-RL, newest model, 2024 baseline
        controllers = [
            ("no_rl", None, "v2026_09"),
            ("rl_2026", str(pathlib.Path(args.new_model or NEW_MODEL).resolve()), args.obs_layout),
            ("rl_2024", OLD_MODEL, "v2026_09"),
        ]

    # Always add no-RL variants if requested
    if args.no_rl_variants:
        existing_names = {c[0] for c in controllers}
        for name, path, layout in [
            ("no_rl_fixed_30", None, "v2026_09"),
            ("no_rl_fixed_60", None, "v2026_09"),
            ("no_rl_fixed_90", None, "v2026_09"),
            ("no_rl_fixed_120", None, "v2026_09"),
            ("no_rl_actuated", None, "v2026_09"),
            ("no_rl_max_pressure", None, "v2026_09"),
            ("no_rl_longest_queue", None, "v2026_09"),
        ]:
            if name not in existing_names:
                controllers.append((name, path, layout))
    return controllers


def main():
    args = parse_args()
    horizon = args.horizon
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    import traffic as tr  # ensure module importable once for env registration
    del tr

    controllers = parse_controllers(args)
    names = [c[0] for c in controllers]
    if len(set(names)) != len(names):
        raise SystemExit(f"duplicate controller names: {names}")
    base = names[0]

    regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]
    for r in regimes:
        if r not in REGIMES:
            raise SystemExit(f"unknown regime {r!r} (choose from {REGIMES})")

    if args.densities:
        densities = [float(d) for d in args.densities.split(",") if d.strip()]
    else:
        # auto-detect from the routes dir (supports held-out grids)
        dens = set()
        for regime in regimes:
            for f in args.routes_dir.glob(f"{regime}-*.rou.xml"):
                stem = f.stem[len(regime) + 1:].removesuffix(".rou")
                try:
                    dens.add(float(stem))
                except ValueError:
                    pass
        if not dens:
            raise SystemExit(f"no route files matching <regime>-<density>.rou.xml in {args.routes_dir}")
        densities = sorted(dens)

    print(f"controllers: { {n: (p or 'none', l) for n, p, l in controllers} }")
    print(f"regimes: {regimes}  densities: {densities}")
    print(f"horizon:   {horizon}   base: {base}")
    print(f"output:    {out_dir}", flush=True)

    results = {r: {} for r in regimes}
    for regime in regimes:
        for density in densities:
            # Find ALL route files matching this regime-density (multi-seed support)
            route_files = sorted(args.routes_dir.glob(f"{regime}-{density}-seed*.rou.xml"))
            # Also check for legacy single route file
            legacy_route = args.routes_dir / f"{regime}-{density}.rou.xml"
            if legacy_route.exists() and not route_files:
                route_files = [legacy_route]
            if not route_files:
                raise SystemExit(f"missing route file(s) for {regime}-{density} in {args.routes_dir}")
            print(f"[{regime} {density}] ({len(route_files)} route files)", flush=True)
            entry = {}
            for name, model_path, layout in controllers:
                use_rl = model_path is not None
                # Run on each route file, then aggregate
                route_results = []
                for route_path in route_files:
                    seed_results = []
                    for seed in range(args.seeds):
                        # Determine no_rl_variant from controller name
                        nr_variant = None
                        if not use_rl and name.startswith("no_rl_"):
                            nr_variant = name.replace("no_rl_", "")
                        result = run_one(
                            f"{name}-{regime}-{density}-{route_path.stem}-seed{seed}",
                            use_rl,
                            route_path,
                            model_path,
                            horizon,
                            layout,
                            args.obs_noise,
                            seed=seed,
                            no_rl_variant=nr_variant,
                        )
                        seed_results.append(result)
                    route_results.append(aggregate_results(seed_results))
                # Aggregate across routes
                entry[name] = aggregate_results(route_results)
            results[regime][density] = entry
            fmt = lambda d: (
                f"{d['mean']:.1f}±{d['std']:.1f}"
                if d and isinstance(d, dict) and d.get("mean") is not None
                else "NA"
            )
            waits = "  ".join(f"{n}={fmt(entry[n])}" for n in names)
            print(f"    {waits}", flush=True)

    # dump csv: regime,density,<controllers...>,ratio_<c>/<base>...
    with open(out_dir / "results.csv", "w") as f:
        w = csv.writer(f)
        ratio_cols = [f"ratio_{n}/{base}" for n in names if n != base]
        w.writerow(["regime", "density", *names, *ratio_cols])
        for regime in regimes:
            for density in densities:
                r = results[regime][density]
                base_w = r[base]["wait"]["mean"] if r.get(base) and r[base].get("wait") else None
                row = [regime, density] + [
                    f"{r[n]['wait']['mean']:.1f}±{r[n]['wait']['std']:.1f}"
                    if r.get(n) and r[n].get("wait") and r[n]["wait"].get("mean") is not None
                    else ""
                    for n in names
                ]
                for n in names:
                    if n == base:
                        continue
                    cw = r[n]["wait"] if r.get(n) and r[n].get("wait") else None
                    row.append(
                        f"{cw['mean'] / base_w:.3f}"
                        if (base_w and cw and cw.get("mean") is not None)
                        else ""
                    )
                w.writerow(row)

    # per-phase max green duration + switch counts (deep-dive data)
    with open(out_dir / "green_duration.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["regime", "density", "model", "phase", "max_green", "switch_count"])
        for regime in regimes:
            for density in densities:
                r = results[regime][density]
                for n in names:
                    d = r.get(n)
                    for p in range(4):
                        w.writerow([
                            regime, density, n, p,
                            d["max_green"][p] if d and d["max_green"] else "",
                            d["switches"][p] if d and d["switches"] else "",
                        ])

    # flow-based metrics: one row per (route, controller)
    with open(out_dir / "metrics.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["regime", "density", "controller", "wait_mean",
                    "tl_mean", "tl_comp_mean", "tw_mean", "tw_comp_mean",
                    "dur_mean", "completed", "inserted"])
        for regime in regimes:
            for density in densities:
                for n in names:
                    d = results[regime][density].get(n)
                    if not d:
                        continue
                    fmt = lambda k: (
                        f"{d[k]['mean']:.2f}"
                        if d.get(k) and d[k].get("mean") is not None
                        else ""
                    )
                    w.writerow([
                        regime, density, n, fmt("wait"),
                        fmt("tl_mean"), fmt("tl_comp_mean"),
                        fmt("tw_mean"), fmt("tw_comp_mean"), fmt("dur_mean"),
                        d.get("completed", {}).get("mean", "") if d.get("completed") else "",
                        d.get("inserted", {}).get("mean", "") if d.get("inserted") else "",
                    ])

    # per-controller summary: unweighted + demand-weighted (by density) means
    def agg(metric, weighted):
        out = []
        for n in names:
            vals = []
            for regime in regimes:
                for density in densities:
                    d = results[regime][density].get(n)
                    if d and d.get(metric):
                        val = d[metric]
                        if isinstance(val, dict):
                            val = val.get("mean")
                        if val is not None:
                            vals.append((float(density), val))
            if not vals:
                out.append("")
                continue
            if weighted:
                tot_w = sum(w for w, _ in vals)
                out.append(sum(w * v for w, v in vals) / tot_w)
            else:
                out.append(sum(v for _, v in vals) / len(vals))
        return out

    with open(out_dir / "metrics_summary.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["controller", "wait_mean", "tl_mean", "tl_comp_mean",
                    "tw_mean", "tw_comp_mean", "dur_mean",
                    "completed_total", "inserted_total",
                    "wait_demand_weighted", "tl_demand_weighted"])
        totals = {}
        for n in names:
            totals[n] = [0, 0]
            for rg in regimes:
                for density in densities:
                    d = results[rg][density].get(n)
                    if d:
                        for ki, k in enumerate(("completed", "inserted")):
                            val = d.get(k, {})
                            if isinstance(val, dict):
                                val = val.get("mean", 0) or 0
                            totals[n][ki] += val or 0
        for i, n in enumerate(names):
            w.writerow([
                n,
                agg("wait", False)[i], agg("tl_mean", False)[i],
                agg("tl_comp_mean", False)[i], agg("tw_mean", False)[i],
                agg("tw_comp_mean", False)[i], agg("dur_mean", False)[i],
                totals[n][0], totals[n][1],
                agg("wait", True)[i], agg("tl_mean", True)[i],
            ])

    # per-approach waiting time for fairness analysis
    with open(out_dir / "approach_waits.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["regime", "density", "controller", "approach",
                    "mean_wait_mean", "mean_wait_std",
                    "max_wait_mean", "max_wait_std"])
        for regime in regimes:
            for density in densities:
                for n in names:
                    d = results[regime][density].get(n)
                    if not d or not d.get("approach_waits"):
                        continue
                    for approach in ["W", "N", "E", "S"]:
                        aw = d["approach_waits"].get(approach, {})
                        w.writerow([
                            regime, density, n, approach,
                            f"{aw.get('mean_wait_mean', 0):.4f}",
                            f"{aw.get('mean_wait_std', 0):.4f}",
                            f"{aw.get('max_wait_mean', 0):.4f}",
                            f"{aw.get('max_wait_std', 0):.4f}",
                        ])

    # plot: row 1 waits, row 2 ratio vs base, row 3 max green duration
    palette = ["black", "tab:red", "tab:blue", "tab:green", "tab:orange", "tab:purple", "tab:brown"]
    colors = {n: (palette[i] if i < len(palette) else None) for i, n in enumerate(names)}
    fig, axes = plt.subplots(5, len(regimes), figsize=(5 * len(regimes), 20), squeeze=False)
    for i, regime in enumerate(regimes):
        ax = axes[0][i]
        ax.set_title(f"{regime}")
        for n in names:
            c = colors[n]
            xs, ys = [], []
            for d in densities:
                r = results[regime][d].get(n)
                if r and r.get("wait") and r["wait"].get("mean") is not None:
                    xs.append(float(d))
                    ys.append(float(r["wait"]["mean"]))
            ax.plot(xs, ys, "o-", color=c, label=n)
        ax.set_xlabel("density (veh/s)")
        ax.set_ylabel("mean wait/action")
        ax.legend()

        ax = axes[1][i]
        ax.axhline(1.0, color="gray", ls="--", lw=1)
        for n in names:
            if n == base:
                continue
            xs, ys = [], []
            for d in densities:
                r = results[regime][d]
                base_w = r[base]["wait"]["mean"] if r.get(base) and r[base].get("wait") else None
                rl_w = r[n]["wait"]["mean"] if r.get(n) and r[n].get("wait") else None
                if base_w and rl_w:
                    xs.append(float(d))
                    ys.append(float(rl_w / base_w))
            ax.plot(xs, ys, "o-", color=colors[n], label=f"{n}/{base}")
        ax.axhline(0.75, color="green", ls=":", lw=1)
        ax.set_xlabel("density (veh/s)")
        ax.set_ylabel(f"controller / {base} ratio")
        ax.set_ylim(0, None)
        ax.legend()

        ax = axes[2][i]
        ax.set_title(f"{regime} — max green duration")
        for n in names:
            c = colors[n]
            xs, ys = [], []
            for d in densities:
                r = results[regime][d].get(n)
                if r and r.get("max_green"):
                    mg = r["max_green"]
                    mg_val = mg["mean"] if isinstance(mg, dict) and mg.get("mean") is not None else (max(mg) if isinstance(mg, list) else None)
                    if mg_val is not None:
                        xs.append(float(d))
                        ys.append(float(mg_val))
            ax.plot(xs, ys, "o-", color=c, label=n)
        ax.axhline(30, color="gray", ls="--", lw=1)
        ax.set_xlabel("density (veh/s)")
        ax.set_ylabel("max green (s)")
        ax.legend()

        ax = axes[3][i]
        ax.set_title(f"{regime} — delay per inserted vehicle")
        for n in names:
            xs, ys = [], []
            for d in densities:
                r = results[regime][d].get(n)
                if r and r.get("tl_mean") and r["tl_mean"].get("mean") is not None:
                    xs.append(float(d))
                    ys.append(float(r["tl_mean"]["mean"]))
            ax.plot(xs, ys, "o-", color=colors[n], label=n)
        ax.set_xlabel("density (veh/s)")
        ax.set_ylabel("mean timeLoss (s/veh, all inserted)")
        ax.legend()

        ax = axes[4][i]
        ax.set_title(f"{regime} — throughput (completed trips)")
        for n in names:
            xs, ys = [], []
            for d in densities:
                r = results[regime][d].get(n)
                if r and r.get("completed") and r["completed"].get("mean") is not None:
                    xs.append(float(d))
                    ys.append(float(r["completed"]["mean"]))
            ax.plot(xs, ys, "o-", color=colors[n], label=n)
        ax.set_xlabel("density (veh/s)")
        ax.set_ylabel("trips completed")
        ax.legend()
    fig.suptitle(f"Sweep horizon={horizon}s — waiting stock, delay/trip & throughput")
    fig.tight_layout()
    out_png = out_dir / "sweep_plot.png"
    fig.savefig(out_png, dpi=110)
    print(f"\nwrote {out_dir / 'results.csv'}, {out_dir / 'green_duration.csv'} and {out_png}")


if __name__ == "__main__":
    main()
