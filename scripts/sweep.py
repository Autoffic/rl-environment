"""Sweep: compare no-RL (round-robin/fixed cycle) against one or more RL models.

Usage:
  # Compare a single RL model against no-RL
  python scripts/sweep.py --model models/<run>/best_model.zip

  # Compare multiple RL models against no-RL
  python scripts/sweep.py --model models/run1/best_model.zip --model models/run2/best_model.zip

  # Or use custom labels
  python scripts/sweep.py --controller no_rl=none --controller rl_a=./models/a/best_model.zip --controller rl_b=./models/b/best_model.zip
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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).parents[1]
LOGGING_OUTPUT = ROOT / "logging_outputs"

REGIMES = ["uniform", "optimal", "very_optimal"]
DENSITIES = [0.1, 0.2, 0.4]

HORIZON = 2000


def run_one(tag, use_rl, route_path, model_path=None, horizon=HORIZON):
    import traffic as tr

    tr.LOG_TO_FILE = True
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

    return {
        "wait": (sum(waits) / len(waits)) if waits else None,
    }


def parse_args():
    import argparse

    p = argparse.ArgumentParser(
        description="Sweep no-RL vs one or more RL models across the test route grid."
    )
    p.add_argument("--horizon", type=int, default=HORIZON)
    p.add_argument("--out", type=pathlib.Path, default=ROOT / "sweep_results")
    p.add_argument(
        "--controller",
        action="append",
        default=[],
        help="key=value pair where value is 'none' for no-RL/round-robin, or path to model .zip",
    )
    p.add_argument(
        "--model",
        type=str,
        action="append",
        default=[],
        help="path to RL model .zip (labelled rl_1, rl_2, ...)",
    )
    return p.parse_args()


def main():
    args = parse_args()
    horizon = args.horizon
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    import traffic as tr  # ensure module importable once for env registration
    del tr

    controllers = {}
    for c in args.controller:
        if "=" not in c:
            continue
        k, v = c.split("=", 1)
        k = k.strip()
        v = v.strip()
        if v.lower() in ("none", "rr", "round_robin", "no_rl", "norrl", "fixed", "default"):
            controllers[k] = {"type": "none", "path": None}
        else:
            controllers[k] = {"type": "rl", "path": str(pathlib.Path(v).resolve())}

    for i, m in enumerate(args.model):
        name = f"rl_{i + 1}" if len(args.model) > 1 else "rl"
        controllers[name] = {"type": "rl", "path": str(pathlib.Path(m).resolve())}

    if not controllers:
        controllers["no_rl"] = {"type": "none", "path": None}

    controller_names = list(controllers.keys())
    print('controllers:', {k: v['type'] + (':' + v['path'] if v['path'] else '') for k, v in controllers.items()})
    print(f"horizon:     {horizon}")
    print(f"output:      {out_dir}", flush=True)

    results = {}
    for regime in REGIMES:
        results[regime] = {}
        for density in DENSITIES:
            route = ROOT / "sumo-files" / "test-routes" / f"{regime}-{density}.rou.xml"
            print(f"[{regime} {density}]", flush=True)
            results[regime][density] = {}
            for cname in controller_names:
                cinfo = controllers[cname]
                if cinfo["type"] == "none":
                    res = run_one(f"{cname}-{regime}-{density}", False, route, None, horizon)
                else:
                    res = run_one(f"{cname}-{regime}-{density}", True, route, cinfo["path"], horizon)
                results[regime][density][cname] = res
                fmt = lambda d: f"{d['wait']:.1f}" if d and d["wait"] is not None else "NA"
                print(f"    {cname}={fmt(res)}", flush=True)

    base = controller_names[0]
    with open(out_dir / "results.csv", "w") as f:
        w = csv.writer(f)
        header = ["regime", "density"] + controller_names
        for cname in controller_names:
            if cname != base:
                header.append(f"ratio_{cname}/{base}")
        w.writerow(header)
        for regime in REGIMES:
            for density in DENSITIES:
                r = results[regime][density]
                row = [regime, density]
                for cname in controller_names:
                    row.append(r[cname]["wait"] if r.get(cname) and r[cname]["wait"] is not None else "")
                base_w = r[base]["wait"] if r.get(base) and r[base]["wait"] is not None else None
                for cname in controller_names:
                    if cname == base:
                        continue
                    cw = r[cname]["wait"] if r.get(cname) and r[cname]["wait"] is not None else None
                    if base_w and cw:
                        row.append(f"{cw / base_w:.3f}")
                    else:
                        row.append("")
                w.writerow(row)

    colors = ["black", "tab:red", "tab:blue", "tab:green", "tab:orange", "tab:purple", "tab:brown"]
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    for i, regime in enumerate(REGIMES):
        ax = axes[0][i]
        ax.set_title(f"{regime}")
        for ci, cname in enumerate(controller_names):
            xs, ys = [], []
            for d in DENSITIES:
                res = results[regime][d].get(cname)
                if res and res["wait"] is not None:
                    xs.append(d)
                    ys.append(res["wait"])
            ax.plot(xs, ys, "o-", color=colors[ci % len(colors)], label=cname)
        ax.set_xlabel("density (veh/s)")
        ax.set_ylabel("mean wait/action")
        ax.legend(fontsize=8)

        ax = axes[1][i]
        ax.axhline(1.0, color="gray", ls="--", lw=1)
        for ci, cname in enumerate(controller_names):
            if cname == base:
                continue
            xs, ys = [], []
            for d in DENSITIES:
                r = results[regime][d]
                bw = r[base]["wait"] if r.get(base) and r[base]["wait"] is not None else None
                cw = r[cname]["wait"] if r.get(cname) and r[cname]["wait"] is not None else None
                if bw and cw:
                    xs.append(d)
                    ys.append(cw / bw)
            ax.plot(xs, ys, "o-", color=colors[ci % len(colors)], label=f"{cname}/{base}")
        ax.set_xlabel("density (veh/s)")
        ax.set_ylabel(f"ratio / {base}")
        ax.set_ylim(0, None)
        ax.legend(fontsize=8)

    fig.suptitle(f"Sweep horizon={horizon}s — mean waiting per action")
    fig.tight_layout()
    out_png = out_dir / "sweep_plot.png"
    fig.savefig(out_png, dpi=110)
    print(f"\nwrote {out_dir / 'results.csv'} and {out_png}")


if __name__ == "__main__":
    main()
