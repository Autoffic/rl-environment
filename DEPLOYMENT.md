# Deployment Guide — Traffic Intersection RL Controller

## Production Champion

| Item | Value |
|---|---|
| **Checkpoint** | `models/deployment/champ_raw_phase/best_model.zip` |
| **Experiment** | `champ_raw_phase` (raw_phase obs + throughput_waiting reward + curriculum, 500k steps) |
| **Observation** | `raw_phase` — 12 lane counts + current phase index (13 dims, camera-detectable) |
| **Reward** | `throughput_waiting` — passing fraction − normalized waiting (scaled ×100) |
| **Environment** | Curriculum on (very_optimal → uniform), forced-switch off, 30s green / 10s yellow |
| **Held-out delay ratio** | 0.805 vs no-RL fixed cycle (~19% cut) on 18 unseen regime×density cells |
| **vs rl_2024** | ≈ parity (0.810 vs 0.810 demand-weighted) |
| **Throughput** | Identical to no-RL (9500/9500 trips on held-out grid) |
| **Noise robustness** | σ=0.15 detection noise → 0.858; σ=0.30 → 0.887 (graceful degradation) |

## Files

| Path | Purpose |
|---|---|
| `models/deployment/champ_raw_phase/best_model.zip` | Production PPO checkpoint |
| `models/deployment/champ_raw_phase/train_config.json` | Exact training knobs (reproducible) |
| `configs.json` | Central experiment configuration (see below) |
| `scripts/train.py` | Training entry point (`--help` for all flags) |
| `scripts/sweep.py` | Evaluation sweep (`--help` for all flags) |
| `scripts/run_auto_tuning.py` | Automated train → sweep → log grid |
| `tuning_logs/master_comparison.csv` | All 41 experiment results |
| `sweep_results/metrics/leaderboard.csv` | Proper-metric leaderboard (tripinfo delay/vehicle) |
| `sweep_results/heldout/leaderboard.csv` | Held-out validation leaderboard |

## How to Change Configs for Future Experiments

`configs.json` is the single source of truth. Every value maps 1:1 to a
`scripts/train.py` CLI flag (underscores → dashes; booleans → `--flag` /
`--no-flag`).

### Structure

| Section | Purpose |
|---|---|
| `run_shape` | Global run-shape knobs (timesteps, horizons, seed) |
| `defaults` | Baseline train.py knob values; variants override only what they change |
| `observation_variants` | Named observation-layout presets |
| `reward_variants` | Named reward presets (single component or weighted combos) |
| `env_variants` | Named environment / switch / curriculum presets |
| `experiments.matrix` | Cartesian cross of observation × reward × environment presets |
| `experiments.extras` | One-off named experiments |
| `sweep` | Controllers + horizon for evaluation |
| `deployment` | Production checkpoint + retraining command |

### Adding a New Variant

1. Add a named block under `observation_variants`, `reward_variants`, or
   `env_variants` in `configs.json`.
2. Reference it by name in `experiments.matrix` (Cartesian cross) or
   `experiments.extras` (one-off).
3. Run: `python scripts/run_auto_tuning.py --only <experiment_name>`

### Example: Add a New Observation Variant

```json
"observation_variants": {
    "raw_phase": { "obs_mode": "raw_phase" },
    "my_new_obs":  { "obs_mode": "spec25" }
}
```

Then reference `"my_new_obs"` in `experiments.matrix.observation`.

### Changing a Single Knob

Edit `defaults` (affects all variants) or add an override inside a specific
variant block:

```json
"defaults": {
    "learning_rate": 0.0003,   // changed for all experiments
    ...
}
```

## Retraining the Deployment Model

```bash
# Source the environment first
source setup.sh

# Retrain champ_raw_phase fresh (≈1.75 h on this hardware)
python scripts/train.py \
    --tag champ_raw_phase \
    --obs-mode raw_phase \
    --reward-mode throughput_waiting \
    --curriculum \
    --min-green 30 --max-green 120 --yellow-time 10 \
    --timesteps 500000 --sumo-horizon 20000 --seed 42 \
    --forced-switch-penalty 1 --switch-penalty 15 \
    --anti-starvation-threshold 60 --anti-starvation-penalty 0.25 \
    --reward-scale 100 --reward-clip 200 \
    --queue-pressure-penalty 0 \
    --n-train-envs 8 --n-eval-envs 2 \
    --learning-rate 0.001 --batch-size 256 \
    --n-steps 2048 --n-epochs 10 --ent-coeff 0.1 --gamma 0.99 \
    --no-force-switch-after-max-green
```

The best model is saved to
`models/<timestamp>-TrafficIntersection-TripleLaneGUI-ppo-champ_raw_phase/best_model.zip`.
Copy `best_model.zip` to `models/deployment/champ_raw_phase/` to promote.

## Evaluating the Deployment Model

```bash
source setup.sh
python scripts/sweep.py \
    --horizon 2000 \
    --routes-dir sumo-files/test-routes \
    --controller no_rl=none \
    --controller rl_2024=models/2024-08-05\ 21_20_54.921009-TrafficIntersection-TripleLaneGUI-ppo/best_model.zip \
    --controller rl_trained=models/deployment/champ_raw_phase/best_model.zip@v2026_08
```

The `@v2026_08` suffix tells sweep the model expects raw lane counts +
phase (the `raw_phase` observation layout). For `spec25` models use
`@spec25`.

## What Was Pruned (Failed Configs)

These variants were tested and discarded — history preserved in git:

| Variant | Reason |
|---|---|
| Fraction-based observations | 1.2–3.2× worse delay at any budget |
| `raw_phase_elapsed` / aug18 obs | Lost on held-out validation |
| Emission / speed reward modes | 1.32× worse delay |
| Starvation-focused shaping | 2.9–5.4× worse delay |
| Waiting-decrease reward | Did not beat throughput_waiting |
| Forced-switch ON | Slightly worse than OFF (0.963 vs 0.949) |
| 1M training steps | Overtrains (0.986 vs 0.949 at 500k) |

## Reproducibility

All 41 experiments are logged in `tuning_logs/master_comparison.csv` with
exact knobs. Each experiment folder under `experiments/` contains its own
`config.json` snapshot. The deployment checkpoint's exact knobs are in
`models/deployment/champ_raw_phase/train_config.json`.

## Required Environment

```bash
source setup.sh    # sets SUMO_HOME, LIBSUMO_AS_TRACI=1
```

Requires: stable-baselines3, gymnasium, sumo (libsumo), matplotlib.
