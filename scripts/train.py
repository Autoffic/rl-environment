from stable_baselines3 import PPO
from stable_baselines3 import A2C
import stable_baselines3.common.env_checker
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env.subproc_vec_env import SubprocVecEnv
from stable_baselines3.common.vec_env.dummy_vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecNormalize
import gymnasium as gym
import multiprocessing
from stable_baselines3.common.callbacks import EvalCallback, CallbackList

from datetime import datetime

import sys
from pathlib import Path
import os
import numpy as np
import signal

# Training constants
TRAFFIC_INTERSECTION_TYPE = "triple"
TOTAL_TIMESTEPS_FOR_SUMO = 20_000  # per-episode SUMO horizon (shorter -> envs reset
# more often -> less difficulty mixing per rollout,
# and the critic tracks the curriculum faster)
TOTAL_TIMESTEPS_FOR_MODEL = 5_00_000  # call env.step() this many times (overridable via --timesteps)
EVAL_TIMESTEPS = 1_000

# Lunar-Lander-style curriculum: between-episode difficulty ramps with
# training time (0.05 + very-imbalanced -> 0.4 + uniform), and each route file
# carries a light within-episode ±10% demand ramp.
CURRICULUM = False
UPDATES_PER_STAGE = 1  # advance the difficulty every PPO update (smoothest ramp)

# reward-reform knobs (see TrafficIntersectionEnvTripleLaneGUI.step):
# score is hard-clipped to ±REWARD_CLIP and the spiky quadratic wait-term is cut.
REWARD_CLIP = 200.0
# A/B knob: obs-15 (with elapsed-green) vs obs-14 (AUG18 configuration).
INCLUDE_ELAPSED_GREEN = False
QUEUE_PRESSURE_PENALTY = 0.0
EARLY_TRUNCATION_PENALTY = 0.0

FORCED_SWITCH_PENALTY = 1.0
SWITCH_PENALTY = 15.0
ANTI_STARVATION_THRESHOLD = 60.0
ANTI_STARVATION_PENALTY = 0.25
GENERATE_NEW_ROUTE_FILES = True

# times
MIN_GREEN_TIME = 30
MAX_GREEN_TIME = 120
YELLOW_TIME = 10

# number of environments for training and evaluations
N_TRAIN_ENVS = 8
N_EVAL_ENVS = 2

# Hyper-Parameters
VERBOSE = 1
BATCH_SIZE = 256
N_STEPS = 2048
N_EPOCHS = 10
ENT_COEFF = 0.1
GAMMA = 0.99
LEARNING_RATE = 1e-3
# Evaluation
EVAL_FREQ = N_STEPS  # evaluate after each training session
EVAL_EPISODES = 20  # run evaluation for 20 episodes


def get_env(
    env_name="TrafficIntersectionEnv{}LaneGUI-v1".format(
        TRAFFIC_INTERSECTION_TYPE.capitalize()
    ),
    multi=True,
    use_gui=False,
    subprocess=True,
    n_envs=multiprocessing.cpu_count(),
    min_green=MIN_GREEN_TIME,
    max_green=MAX_GREEN_TIME,
    yellow_time=YELLOW_TIME,
    _seed=1,
    total_timesteps=TOTAL_TIMESTEPS_FOR_SUMO,
    generate_new_route_files: bool = GENERATE_NEW_ROUTE_FILES,
    base_seed: int | None = None,
    forced_switch_penalty: float = FORCED_SWITCH_PENALTY,
    switch_penalty: float = SWITCH_PENALTY,
    anti_starvation_threshold: float = ANTI_STARVATION_THRESHOLD,
    anti_starvation_penalty: float = ANTI_STARVATION_PENALTY,
    early_truncation_penalty: float = EARLY_TRUNCATION_PENALTY,
    passing_reward_weight: float = 1.0,
    waiting_time_reward_weight: float = 0.8,
    reward_scale: float = 100.0,
    reward_clip: float = REWARD_CLIP,
    queue_pressure_penalty: float = QUEUE_PRESSURE_PENALTY,
    curriculum: bool = False,
    curriculum_progress: float | None = None,
    include_elapsed_green: bool = INCLUDE_ELAPSED_GREEN,
    obs_mode: str | None = None,
    reward_mode: str = "throughput_waiting",
    force_switch_after_max_green: bool | None = None,
    obs_noise: float = 0.0,
):

    from custom_gym.envs.custom_env_dir.TrafficIntersectionEnvTripleLaneGUI import (
        TrafficIntersectionEnvTripleLaneGUI,
    )

    env_kwargs = {
        "use_gui": use_gui,
        "min_green": min_green,
        "max_green": max_green,
        "yellow_time": yellow_time,
        "total_timesteps": total_timesteps,
        "generate_new_route_files": generate_new_route_files,
        "forced_switch_penalty": forced_switch_penalty,
        "switch_penalty": switch_penalty,
        "anti_starvation_threshold": anti_starvation_threshold,
        "anti_starvation_penalty": anti_starvation_penalty,
        "early_truncation_penalty": early_truncation_penalty,
        "passing_reward_weight": passing_reward_weight,
        "waiting_time_reward_weight": waiting_time_reward_weight,
        "reward_scale": reward_scale,
        "reward_clip": reward_clip,
        "queue_pressure_penalty": queue_pressure_penalty,
        "curriculum": curriculum,
        "curriculum_progress": curriculum_progress,
        "include_elapsed_green": include_elapsed_green,
        "obs_mode": obs_mode,
        "reward_mode": reward_mode,
        "force_switch_after_max_green": force_switch_after_max_green,
        "obs_noise": obs_noise,
    }

    # startmethod based on the platform, fork for linux and forkserver for windows
    # see: https://docs.python.org/3/library/multiprocessing.html#the-spawn-and-forkserver-start-methods
    start_method = "fork" if sys.platform == "linux" else "spawn"

    if multi:
        if subprocess:

            def make_env(env_id, seed):
                def _init():
                    env_kwargs_per_env = dict(env_kwargs)
                    if base_seed is not None:
                        env_kwargs_per_env["seed"] = base_seed + seed
                    env = Monitor(gym.make(env_id, **env_kwargs_per_env))
                    # env.seed(seed)
                    return env

                return _init

            n_envs = min(
                n_envs, multiprocessing.cpu_count() - 1
            )  # don't allocate more subprocesses than logical cores.
            envs = [make_env(env_name, seed) for seed in range(n_envs)]

            envs = SubprocVecEnv(envs, start_method=start_method)
        else:
            envs = make_vec_env(
                env_name,
                n_envs=n_envs,
                seed=_seed,
                vec_env_cls=DummyVecEnv,
                env_kwargs=env_kwargs,
            )

        return envs
    else:
        env = Monitor(gym.make(env_name, **env_kwargs))
        return env


class TensorboardCallback(BaseCallback):

    def __init__(self, save_path: Path, log_path: Path, verbose=0, save_steps=5000):
        super(TensorboardCallback, self).__init__(verbose)
        self.save_path: Path = save_path
        self.log_path: Path = log_path
        self.save_steps: int = save_steps
        self.max_reward: float = -10e10000000

    def _on_training_start(self) -> None:
        return super()._on_training_start()

    def _on_step(self) -> bool:

        self.logger.record("training:avg_reward", np.average(self.locals["rewards"]))
        self.logger.record(
            "training:average_waiting_time",
            np.average([info["average_waiting_time"] for info in self.locals["infos"]]),
        )
        self.logger.record(
            "training:waiting_time",
            np.average([info["waiting_time"] for info in self.locals["infos"]]),
        )
        self.logger.record(
            "training:vehicle_count",
            np.average(
                [info["last_step_vehicle_count"] for info in self.locals["infos"]]
            ),
        )
        self.logger.record(
            "training:vehicle_entered",
            np.average([info["vehicle_entered"] for info in self.locals["infos"]]),
        )
        self.logger.record(
            "training:forced_switch",
            np.average([info["forced_switch"] for info in self.locals["infos"]]),
        )
        self.logger.record(
            "training:early_truncation",
            np.average([info["early_truncation"] for info in self.locals["infos"]]),
        )
        self.logger.record(
            "training:max_grn_duration",
            np.average([info["max_grn_duration"] for info in self.locals["infos"]]),
        )
        for phase in range(4):
            self.logger.record(
                f"training:max_grn_phase_durn{phase}",
                np.average(
                    [info["max_grn_phase_durn"][phase] for info in self.locals["infos"]]
                ),
            )

        return True

    def _on_training_end(self) -> None:
        return super()._on_training_end()


class CurriculumCallback(BaseCallback):
    """Advance the shared curriculum progress after every 3rd PPO rollout
    update. Envs (fork subprocesses) read the shared value on each reset, so
    the between-episode difficulty rises with training time, not performance."""

    def __init__(self, progress, total_timesteps: int, n_steps: int = N_STEPS,
                 n_envs: int = N_TRAIN_ENVS, verbose=0):
        super(CurriculumCallback, self).__init__(verbose)
        self.progress = progress
        self.total_updates = max(int(total_timesteps / (n_steps * n_envs)), 1)
        self.update_count = 0
        self.progress.value = 0.0

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> bool:
        self.update_count += 1
        if self.update_count % UPDATES_PER_STAGE == 0:
            self.progress.value = min(self.update_count / self.total_updates, 1.0)
        return True


def parse_args():
    """Expose every training knob as a CLI flag (defaults = module constants).

    Used by scripts/run_auto_tuning.py to sweep observation / reward /
    environment configurations; also handy for one-off manual runs.
    """
    import argparse

    p = argparse.ArgumentParser(description="Train the traffic-intersection PPO agent.")
    # --- run shape ---
    p.add_argument("--timesteps", type=int, default=TOTAL_TIMESTEPS_FOR_MODEL,
                   help="total env.step() calls for training")
    p.add_argument("--sumo-horizon", type=int, default=TOTAL_TIMESTEPS_FOR_SUMO,
                   help="per-episode SUMO horizon (env total_timesteps)")
    p.add_argument("--eval-timesteps", type=int, default=EVAL_TIMESTEPS)
    p.add_argument("--tag", type=str, default="",
                   help="suffix for the model save directory (experiment name)")
    p.add_argument("--seed", type=int, default=None,
                   help="base seed for route generation and SUMO RNG")
    p.add_argument("--no-generate-routes", action="store_true",
                   help="reuse existing route files instead of generating new ones")

    # --- observation ---
    p.add_argument("--include-elapsed-green", action=argparse.BooleanOptionalAction,
                   default=INCLUDE_ELAPSED_GREEN,
                   help="obs-15 (elapsed green in obs) vs obs-14 (AUG18 layout); "
                        "ignored when --obs-mode is given")
    p.add_argument("--obs-mode",
                   choices=["raw", "raw_phase", "raw_phase_elapsed",
                            "fraction_total_phase", "fraction_total_phase_elapsed",
                            "spec25"],
                   default=None,
                   help="observation layout; 'raw' = 2024 lane counts, "
                        "'raw_phase_elapsed' = AUG18, 'fraction_total_phase_elapsed' = current, "
                        "'spec25' = 2026 halting-based 25-dim [0,1] float32")

    # --- reward / env-behavior mode knobs ---
    p.add_argument("--reward-mode", type=str, default="throughput_waiting",
                   help="base reward, or a '+/-joined weighted combination': "
                        "'waiting' (2024 mean-wait), 'throughput_waiting' (current), "
                        "'waiting+0.5*emission', '1.0*emission+0.2*speed', ... "
                        "components: waiting, waiting_decrease, throughput_waiting, "
                        "emission, speed, halting_norm (2026 primary), "
                        "pressure_norm (2026 A), waiting_norm (2026 B)")
    p.add_argument("--force-switch-after-max-green",
                   action=argparse.BooleanOptionalAction, default=None,
                   help="force a switch when a phase is held past max_green "
                        "(default: on iff elapsed green is in the observation)")
    p.add_argument("--obs-noise", type=float, default=0.0,
                   help="sigma of multiplicative detection noise on the "
                        "count-derived observation features (0 = off)")

    # --- environment / curriculum ---
    p.add_argument("--curriculum", action=argparse.BooleanOptionalAction, default=CURRICULUM,
                   help="ramp episode difficulty from very_optimal to uniform over training")
    p.add_argument("--updates-per-stage", type=int, default=UPDATES_PER_STAGE)
    p.add_argument("--min-green", type=int, default=MIN_GREEN_TIME)
    p.add_argument("--max-green", type=int, default=MAX_GREEN_TIME)
    p.add_argument("--yellow-time", type=int, default=YELLOW_TIME)

    # --- reward knobs (passed straight to the env) ---
    p.add_argument("--forced-switch-penalty", type=float, default=FORCED_SWITCH_PENALTY)
    p.add_argument("--switch-penalty", type=float, default=SWITCH_PENALTY)
    p.add_argument("--anti-starvation-threshold", type=float, default=ANTI_STARVATION_THRESHOLD)
    p.add_argument("--anti-starvation-penalty", type=float, default=ANTI_STARVATION_PENALTY)
    p.add_argument("--early-truncation-penalty", type=float, default=EARLY_TRUNCATION_PENALTY)
    p.add_argument("--passing-reward-weight", type=float, default=1.0)
    p.add_argument("--waiting-time-reward-weight", type=float, default=0.8)
    p.add_argument("--reward-scale", type=float, default=100.0)
    p.add_argument("--reward-clip", type=float, default=REWARD_CLIP)
    p.add_argument("--queue-pressure-penalty", type=float, default=QUEUE_PRESSURE_PENALTY)

    # --- PPO hyper-parameters ---
    p.add_argument("--n-train-envs", type=int, default=N_TRAIN_ENVS)
    p.add_argument("--n-eval-envs", type=int, default=N_EVAL_ENVS)
    p.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--n-steps", type=int, default=N_STEPS)
    p.add_argument("--n-epochs", type=int, default=N_EPOCHS)
    p.add_argument("--ent-coeff", type=float, default=ENT_COEFF)
    p.add_argument("--gamma", type=float, default=GAMMA)
    p.add_argument("--eval-episodes", type=int, default=EVAL_EPISODES)
    p.add_argument("--no-vecnormalize", action="store_true",
                   help="disable the VecNormalize reward wrapper")
    p.add_argument("--vecnorm-clip-reward", type=float, default=10.0,
                   help="VecNormalize clip_reward on the training wrapper")
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args()


def train(
    *,
    total_timesteps: int = TOTAL_TIMESTEPS_FOR_MODEL,
    sumo_horizon: int = TOTAL_TIMESTEPS_FOR_SUMO,
    eval_timesteps: int = EVAL_TIMESTEPS,
    tag: str = "",
    base_seed: int | None = None,
    generate_new_route_files: bool = GENERATE_NEW_ROUTE_FILES,
    include_elapsed_green: bool = INCLUDE_ELAPSED_GREEN,
    obs_mode: str | None = None,
    reward_mode: str = "throughput_waiting",
    force_switch_after_max_green: bool | None = None,
    obs_noise: float = 0.0,
    curriculum: bool = CURRICULUM,
    updates_per_stage: int = UPDATES_PER_STAGE,
    min_green: int = MIN_GREEN_TIME,
    max_green: int = MAX_GREEN_TIME,
    yellow_time: int = YELLOW_TIME,
    forced_switch_penalty: float = FORCED_SWITCH_PENALTY,
    switch_penalty: float = SWITCH_PENALTY,
    anti_starvation_threshold: float = ANTI_STARVATION_THRESHOLD,
    anti_starvation_penalty: float = ANTI_STARVATION_PENALTY,
    early_truncation_penalty: float = EARLY_TRUNCATION_PENALTY,
    passing_reward_weight: float = 1.0,
    waiting_time_reward_weight: float = 0.8,
    reward_scale: float = 100.0,
    reward_clip: float = REWARD_CLIP,
    queue_pressure_penalty: float = QUEUE_PRESSURE_PENALTY,
    n_train_envs: int = N_TRAIN_ENVS,
    n_eval_envs: int = N_EVAL_ENVS,
    learning_rate: float = LEARNING_RATE,
    batch_size: int = BATCH_SIZE,
    n_steps: int = N_STEPS,
    n_epochs: int = N_EPOCHS,
    ent_coeff: float = ENT_COEFF,
    gamma: float = GAMMA,
    eval_episodes: int = EVAL_EPISODES,
    use_vecnormalize: bool = True,
    vecnorm_clip_reward: float = 10.0,
    device: str = "auto",
    verbose: int = VERBOSE,
):
    global UPDATES_PER_STAGE
    UPDATES_PER_STAGE = updates_per_stage

    FILE = Path(__file__).resolve()
    ROOT = FILE.parents[1]  # traffic-intersection-rl-environment-sumo root directory
    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))  # add ROOT to PATH
    ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative

    env_name = "TrafficIntersectionEnv{}LaneGUI-v1".format(
        TRAFFIC_INTERSECTION_TYPE.capitalize()
    )

    startTime = datetime.now()

    # model stuffs
    modelType = "ppo"
    use_gui = False

    # path to save the model or load the model from
    models_path = Path(str(ROOT) + "/models").resolve()
    log_path = Path(
        str(ROOT)
        + "/logs/{}-trafficintersection-{}-lane-GUI/".format(
            modelType, TRAFFIC_INTERSECTION_TYPE
        )
    ).resolve()

    env_kwargs = {
        "multi": True,
        "subprocess": True,  # mightnot work with spawn start method
    }

    # shared curriculum progress; envs (fork subprocesses) read this at reset
    curriculum_progress = multiprocessing.Value("d", 0.0)

    # environment for training
    env = get_env(
        env_name=env_name,
        **env_kwargs,
        use_gui=use_gui,
        n_envs=n_train_envs,
        generate_new_route_files=generate_new_route_files,
        total_timesteps=int(sumo_horizon),
        base_seed=base_seed,
        curriculum=curriculum,
        curriculum_progress=curriculum_progress,
        include_elapsed_green=include_elapsed_green,
        obs_mode=obs_mode,
        reward_mode=reward_mode,
        force_switch_after_max_green=force_switch_after_max_green,
        obs_noise=obs_noise,
        min_green=min_green,
        max_green=max_green,
        yellow_time=yellow_time,
        forced_switch_penalty=forced_switch_penalty,
        switch_penalty=switch_penalty,
        anti_starvation_threshold=anti_starvation_threshold,
        anti_starvation_penalty=anti_starvation_penalty,
        early_truncation_penalty=early_truncation_penalty,
        passing_reward_weight=passing_reward_weight,
        waiting_time_reward_weight=waiting_time_reward_weight,
        reward_scale=reward_scale,
        reward_clip=reward_clip,
        queue_pressure_penalty=queue_pressure_penalty,
    )

    # reward-normalization layer: rescales the running return statistics so the
    # shared value function is not chasing the curriculum's shifting reward
    # magnitude (the cause of EV~0 / uniform policy in the Sep-2026 runs).
    # Observations are intentionally NOT normalized (raw, real-world scale, so
    # the trained policy is directly deployable via traffic.py).
    if use_vecnormalize:
        env = VecNormalize(
            env,
            training=True,
            norm_obs=False,
            norm_reward=True,
            clip_reward=vecnorm_clip_reward,
            gamma=gamma,
        )

    # environment for evaluation (fixed 9-grid, no curriculum).
    # Must ALSO be VecNormalize-wrapped (same shape as the training wrapper) or
    # EvalCallback crashes on sync_envs_normalization at the first evaluation.
    # norm_reward=False keeps the eval rewards raw (un-normalized) so
    # eval/mean_reward stays comparable across runs.
    eval_env = get_env(
        env_name=env_name,
        **env_kwargs,
        use_gui=use_gui,
        n_envs=n_eval_envs,
        total_timesteps=int(eval_timesteps),
        base_seed=42,
        include_elapsed_green=include_elapsed_green,
        obs_mode=obs_mode,
        reward_mode=reward_mode,
        force_switch_after_max_green=force_switch_after_max_green,
        obs_noise=obs_noise,
        min_green=min_green,
        max_green=max_green,
        yellow_time=yellow_time,
        forced_switch_penalty=forced_switch_penalty,
        switch_penalty=switch_penalty,
        anti_starvation_threshold=anti_starvation_threshold,
        anti_starvation_penalty=anti_starvation_penalty,
        early_truncation_penalty=early_truncation_penalty,
        passing_reward_weight=passing_reward_weight,
        waiting_time_reward_weight=waiting_time_reward_weight,
        reward_scale=reward_scale,
        reward_clip=reward_clip,
        queue_pressure_penalty=queue_pressure_penalty,
    )
    if use_vecnormalize:
        eval_env = VecNormalize(
            eval_env, training=False, norm_obs=False, norm_reward=False, gamma=gamma
        )

    # stable_baselines3.common.env_checker.check_env(env, warn=True, skip_render_check=True)

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=learning_rate,
        device=device,
        verbose=verbose,
        batch_size=batch_size,
        n_steps=n_steps,
        n_epochs=n_epochs,
        tensorboard_log=log_path,
        ent_coef=ent_coeff,
        gamma=gamma,
    )

    # model = PPO.load(Path(str(models_path) + "/2022_08_26_20_31_22_136701_TrafficIntersection_{}LaneGUI_{}".format(TRAFFIC_INTERSECTION_TYPE.capitalize(), modelType), env=env).resolve().__str__())
    model.set_env(env)

    # ':' isn't a valid file name in windows, since it is used to distinguish drive
    # --tag is appended so each experiment gets a distinguishable model folder
    save_name = "{}-TrafficIntersection-{}LaneGUI-{}".format(
        startTime, TRAFFIC_INTERSECTION_TYPE.capitalize(), modelType
    ).replace(":", "_")
    if tag:
        save_name = f"{save_name}-{tag}"
    save_path = Path(str(models_path) + "/" + save_name).resolve()
    save_path.mkdir(parents=True, exist_ok=True)
    # record the exact configuration used, for later sweeps / debugging
    import json
    (save_path / "train_config.json").write_text(json.dumps({
        "tag": tag,
        "total_timesteps": int(total_timesteps),
        "sumo_horizon": int(sumo_horizon),
        "obs_mode": obs_mode or (
            "fraction_total_phase_elapsed" if include_elapsed_green else "fraction_total_phase"
        ),
        "reward_mode": reward_mode,
        "force_switch_after_max_green": force_switch_after_max_green,
        "obs_noise": obs_noise,
        "include_elapsed_green": include_elapsed_green,
        "curriculum": curriculum,
        "min_green": min_green, "max_green": max_green, "yellow_time": yellow_time,
        "forced_switch_penalty": forced_switch_penalty,
        "switch_penalty": switch_penalty,
        "anti_starvation_threshold": anti_starvation_threshold,
        "anti_starvation_penalty": anti_starvation_penalty,
        "early_truncation_penalty": early_truncation_penalty,
        "passing_reward_weight": passing_reward_weight,
        "waiting_time_reward_weight": waiting_time_reward_weight,
        "reward_scale": reward_scale, "reward_clip": reward_clip,
        "queue_pressure_penalty": queue_pressure_penalty,
        "learning_rate": learning_rate, "batch_size": batch_size,
        "n_steps": n_steps, "n_epochs": n_epochs, "ent_coeff": ent_coeff,
        "gamma": gamma, "n_train_envs": n_train_envs, "n_eval_envs": n_eval_envs,
        "use_vecnormalize": use_vecnormalize, "device": device,
        "base_seed": base_seed,
    }, indent=2))

    # Use deterministic actions for evaluation   # Also saving the best model
    eval_callback = EvalCallback(
        eval_env,
        eval_freq=EVAL_FREQ,
        log_path=log_path,
        best_model_save_path=save_path,
        deterministic=True,
        render=use_gui,
        verbose=verbose,
        n_eval_episodes=eval_episodes,
    )

    def save_on_exit(signum, frame):
        # save the model before exiting
        print(f"Saving to {save_path} before exiting.")
        model.save(save_path.joinpath("exit_before_finished.zip"))
        exit(0)

    signal.signal(signal.SIGINT, save_on_exit)

    callback_list = CallbackList(
        [
            eval_callback,
            TensorboardCallback(
                save_path=save_path, log_path=log_path, save_steps=5000
            ),
            CurriculumCallback(
                curriculum_progress,
                total_timesteps=int(total_timesteps),
                n_steps=n_steps,
                n_envs=n_train_envs,
            ),
        ]
    )
    # ':' isn't a valid name in windows since it is used to differentiate drive
    model.learn(
        total_timesteps=int(total_timesteps),
        reset_num_timesteps=False,
        log_interval=1,
        tb_log_name=f"{'GUI' if use_gui else 'CLI'}-{modelType}-{startTime}".replace(
            ":", "_"
        ),
        callback=callback_list,
    )
    # saving the fully trained model
    model.save(save_path.joinpath("last_timestep.zip"))
    best = save_path / "best_model.zip"
    which = best if best.exists() else save_path / "last_timestep.zip"
    print(f"\nTRAIN DONE. model for sweeps: {which}")


if __name__ == "__main__":
    args = vars(parse_args())
    # map CLI flag names -> train() kwargs
    kwargs = dict(
        total_timesteps=args.pop("timesteps"),
        base_seed=args.pop("seed"),
        generate_new_route_files=not args.pop("no_generate_routes"),
        use_vecnormalize=not args.pop("no_vecnormalize"),
    )
    kwargs.update(args)  # remaining flags already match kwarg names
    train(**kwargs)
