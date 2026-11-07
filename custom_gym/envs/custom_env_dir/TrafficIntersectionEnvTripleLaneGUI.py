from __future__ import print_function
from __future__ import absolute_import

import os
import sys
from genericpath import exists

# checking for sumo_home variable and exiting if it is not found
if "SUMO_HOME" in os.environ:
    tools: str = os.path.join(os.environ["SUMO_HOME"], "tools")
    sys.path.append(tools)
else:
    sys.exit("please declare environment variable 'SUMO_HOME'")

import sumo
import sumo.tools.sumolib as sumolib
from sumo.tools import traci
import gymnasium as gym
import numpy
from typing import Any

from .generateRouteFile import (
    generate_routefile,
    pick_profile,
    curriculum_profile,
)

import pathlib

TRAFFIC_INTERSECTION_TYPE = "triple"
file_separator = os.path.sep
POSSIBLE_TRAFFIC_LIGHT_CONFIGURATION = int(4)
TOTAL_NUMBER_OF_LANES = int(24)
NUMBER_OF_LANES_TO_OBSERVE = int(TOTAL_NUMBER_OF_LANES / 2)
# lane fractions + total vehicles + current phase index (0..3) + elapsed green
# time (seconds). Lane counts are normalized by the total so the distribution
# shape (scale-invariant uniformity) is decoupled from the absolute load.
# The elapsed-green feature is optional (see include_elapsed_green) so the
# obs-14 vs obs-15 regression can be A/B tested.
MAX_OBSERVATION_SIZE = NUMBER_OF_LANES_TO_OBSERVE + 3

# ---------------------------------------------------------------------------
# 2026 spec ("Reward and observation specification"): halting-based 25-dim
# observation + normalized state-quantity rewards. All magic numbers from the
# spec are named here.
# ---------------------------------------------------------------------------
# approaches in fixed order: W, N, E, S (W = E0_*, N = -E1_*, E = -E2_*, S = -E3_*)
APPROACH_EDGE_PREFIXES = ("E0", "-E1", "-E2", "-E3")
# served (green) lanes per action, excluding the always-green index-0 lanes;
# derived from the signal program at startup and asserted against this table
EXPECTED_SERVED_LANES = {
    0: ("-E2_1", "E0_1"),
    1: ("-E3_1", "-E1_1"),
    2: ("-E2_2", "E0_2"),
    3: ("-E3_2", "-E1_2"),
}
# observation scaling constants (fixed, no running-statistics normaliser)
HALTING_OBS_SCALE = 20.0      # per-lane halting count  -> min(x/20, 1)
PHASE_DEMAND_SCALE = 40.0     # per-phase demand D_a   -> min(D_a/40, 1)
ARRIVAL_RATE_SCALE = 0.3      # arrival-rate EMA       -> min(x/0.3, 1)
PHASE_STEPS_CAP = 4           # steps in phase         -> min(x, 4)/4
# EMA alphas
N_COUNT_EMA_ALPHA = 0.02      # N_bar_t = 0.98*N_bar_{t-1} + 0.02*N_t
ARRIVAL_EMA_ALPHA = 0.1       # lambda_bar_a = 0.9*prev + 0.1*lambda_a


def detection_noise_indices(obs_mode: str) -> list[int]:
    """Indices of the observation that come from the DETECTION pipeline
    (vehicle counts / halting counts / demand / arrival rates). Controller
    state (phase one-hot, steps-in-phase) is excluded: the signal controller
    always knows its own phase."""
    lanes = list(range(NUMBER_OF_LANES_TO_OBSERVE))
    if obs_mode == "spec25":
        return lanes + [17, 18, 19, 20, 21, 22, 23, 24]
    if obs_mode.startswith("fraction"):
        return lanes + [NUMBER_OF_LANES_TO_OBSERVE]  # + total count
    return lanes  # raw / raw_phase / raw_phase_elapsed


def apply_detection_noise(
    obs: numpy.ndarray,
    sigma: float,
    obs_mode: str,
    rng: numpy.random.Generator | None = None,
) -> numpy.ndarray:
    """Multiplicative Gaussian detection noise on the count-derived features.

    noisy = clip(value * N(1, sigma), lower, upper) - emulates under/over
    counting from a video object-detection pipeline. sigma=0 returns obs
    unchanged. Controller-derived features are left untouched."""
    if not sigma or sigma <= 0:
        return obs
    rng = rng if rng is not None else numpy.random.default_rng()
    idx = detection_noise_indices(obs_mode)
    noise = rng.normal(1.0, sigma, size=len(idx))
    noisy = numpy.array(obs, dtype=obs.dtype, copy=True)
    for j, i in enumerate(idx):
        if i < len(noisy):
            noisy[i] = max(0.0, noisy[i] * noise[j])
    if obs_mode == "spec25":
        numpy.clip(noisy, 0.0, 1.0, out=noisy)
    return noisy


class TrafficIntersectionEnvTripleLaneGUI(gym.Env):
    connection_index = 0

    def __init__(
        self,
        use_gui: bool = True,
        total_timesteps: int = 5000,
        delta_time: int = 30,
        min_green: int = 15,
        max_green: int = 120,
        yellow_time: int = 7,
        sumocfg_file: str = None,
        network_file: str = None,
        route_file: str = None,
        generate_new_route_files: bool = True,
        reset_if_percentage_stopped: float = 0.8,
        forced_switch_penalty: float = 5.0,
        switch_penalty: float = 15.0,
        anti_starvation_threshold: float = 60.0,
        anti_starvation_penalty: float = 0.25,
        early_truncation_penalty: float = 50.0,
        passing_reward_weight: float = 1.0,
        waiting_time_reward_weight: float = 0.8,
        reward_scale: float = 100.0,
        reward_clip: float = 200.0,
        queue_pressure_penalty: float = 0.2,
        seed: int | None = None,
        mixed_regimes: bool = True,
        curriculum: bool = False,
        curriculum_progress: float = 0.0,
        include_elapsed_green: bool = True,
        obs_mode: str | None = None,
        reward_mode: str = "throughput_waiting",
        force_switch_after_max_green: bool | None = None,
        obs_noise: float = 0.0,
    ) -> None:

        SUMO_FILES = pathlib.Path(__file__).parents[0].joinpath("sumo-files")
        SMALL_MAP_TRIPLE_LANE = SUMO_FILES.joinpath(
            f"small-map-{TRAFFIC_INTERSECTION_TYPE}-lane"
        )

        # keeping track for deleting other route files created
        self.passed_route_file = route_file

        if sumocfg_file is None:
            sumocfg_file = pathlib.Path(str(SMALL_MAP_TRIPLE_LANE) + ".sumocfg")
        if network_file is None:
            network_file = pathlib.Path(str(SMALL_MAP_TRIPLE_LANE) + ".net.xml")
        if route_file is None:  # generating new route file if no route file is passed
            # not choosing the existing one (helpful in multiple environments)
            route_file = generate_routefile(
                intersection_type=TRAFFIC_INTERSECTION_TYPE,
                number_of_time_steps=total_timesteps,
            )

        self.sumocfg_file = sumocfg_file
        self.network_file = network_file
        self.route_file = route_file

        self.action_space = gym.spaces.Discrete(POSSIBLE_TRAFFIC_LIGHT_CONFIGURATION)

        # ------------------------------------------------------------------
        # Observation layout knob (A/B all the way back to the 2024 layout):
        #   raw                          -> 12 raw lane counts                 (2024)
        #   raw_phase                    -> 12 raw counts + phase index        (13)
        #   raw_phase_elapsed            -> 12 raw + phase + elapsed green     (v2026_08)
        #   fraction_total_phase         -> lane fractions + total + phase     (14)
        #   fraction_total_phase_elapsed -> fractions + total + phase + elapsed (v2026_09)
        # `include_elapsed_green` is kept for backwards compatibility: when
        # obs_mode is None it selects between the two fraction layouts.
        # ------------------------------------------------------------------
        OBS_MODES = (
            "raw",
            "raw_phase",
            "raw_phase_elapsed",
            "fraction_total_phase",
            "fraction_total_phase_elapsed",
            "spec25",
        )
        if obs_mode is None:
            obs_mode = (
                "fraction_total_phase_elapsed"
                if include_elapsed_green
                else "fraction_total_phase"
            )
        if obs_mode not in OBS_MODES:
            raise ValueError(f"obs_mode must be one of {OBS_MODES}, got {obs_mode!r}")
        self.obs_mode = obs_mode
        self.use_elapsed_green = obs_mode in ("raw_phase_elapsed", "fraction_total_phase_elapsed")
        self.use_phase = obs_mode not in ("raw", "spec25")
        self.use_fractions = obs_mode.startswith("fraction")
        # 2026 spec: 25-dim halting-based observation in [0, 1] (float32)
        self.is_spec25 = obs_mode == "spec25"
        # kept in sync for any code that still checks it
        self.include_elapsed_green = self.use_elapsed_green
        if self.is_spec25:
            self.observation_size = 25
        else:
            self.observation_size = (
                NUMBER_OF_LANES_TO_OBSERVE
                + (1 if self.use_fractions else 0)
                + (1 if self.use_phase else 0)
                + (1 if self.use_elapsed_green else 0)
            )
        self.observation_space = (
            gym.spaces.Box(low=0.0, high=1.0, shape=(25,), dtype=numpy.float32)
            if self.is_spec25
            else gym.spaces.Box(
                low=0,
                high=1000,
                shape=(int(self.observation_size),),
                dtype=numpy.float64,
            )
        )
        self.state = (
            numpy.zeros(25, dtype=numpy.float32)
            if self.is_spec25
            else numpy.zeros(int(self.observation_size))
        )
        self.render_mode = None

        self.total_timesteps = total_timesteps
        self.delta_time = delta_time
        self.min_green = min_green
        self.max_green = max_green
        self.yellow_time = yellow_time
        self.forced_switch_penalty = forced_switch_penalty
        self.switch_penalty = switch_penalty
        self.anti_starvation_threshold = anti_starvation_threshold
        self.anti_starvation_penalty = anti_starvation_penalty
        self.early_truncation_penalty = early_truncation_penalty
        self.passing_reward_weight = passing_reward_weight
        self.waiting_time_reward_weight = waiting_time_reward_weight
        self.reward_scale = reward_scale
        self.reward_clip = reward_clip if reward_clip is not None and reward_clip > 0 else float("inf")
        self.queue_pressure_penalty = queue_pressure_penalty

        # ------------------------------------------------------------------
        # Reward-shaping knob: picks the base reward function; every additive
        # penalty above stays independently togglable via its weight (0 = off)
        # and reward_clip (0 / None = no clip), so the whole 2024 -> latest
        # reward spectrum is reachable through variables alone.
        #   waiting              -> -mean waiting time per vehicle            (2024)
        #   waiting_decrease     -> improvement in total waiting time
        #   throughput_waiting   -> passing fraction - normalized waiting
        #                           (the current composite, pairs w/ curriculum)
        #   emission             -> -mean CO2 emission of present vehicles
        #   speed                -> +mean speed of present vehicles
        #   halting_norm         -> -H_t / max(1, N_bar_{t-1})    (2026 spec, primary)
        #   pressure_norm        -> -|P_t| / max(1, N_bar_{t-1})  (2026 spec, comparison A)
        #   waiting_norm         -> -Wt_t / max(1, N_bar_{t-1})   (2026 spec, comparison B)
        #
        # Components can also be COMBINED with weights in `reward_mode`:
        #   "waiting"                          (single, as before)
        #   "waiting+0.5*emission"             (weighted sum)
        #   "1.0*emission+0.2*speed+waiting"   (any mix; w=1.0 when omitted)
        # Note the natural scales differ (waiting ~ 0..-10 s/veh,
        # throughput_waiting ~ +/-100 via reward_scale, emission ~ -1000s mg/s,
        # speed ~ 0..13 m/s) - pick weights to balance them; reward_clip still
        # bounds the total.
        # ------------------------------------------------------------------
        REWARD_COMPONENTS = (
            "waiting",
            "waiting_decrease",
            "throughput_waiting",
            "emission",
            "speed",
            "halting_norm",
            "pressure_norm",
            "waiting_norm",
        )

        def parse_reward_mode(spec: str):
            """'waiting+0.5*emission' -> [('waiting', 1.0), ('emission', 0.5)]"""
            terms = []
            for part in str(spec).split("+"):
                part = part.strip()
                if not part:
                    continue
                weight, name = 1.0, part
                if "*" in part:
                    w_str, name = part.split("*", 1)
                    try:
                        weight = float(w_str)
                    except ValueError:
                        raise ValueError(
                            f"bad weight in reward_mode term {part!r} (want 'w*name')"
                        )
                if name not in REWARD_COMPONENTS:
                    raise ValueError(
                        f"reward_mode components must be from {REWARD_COMPONENTS}, "
                        f"got {name!r} in {spec!r}"
                    )
                terms.append((name, weight))
            if not terms:
                raise ValueError(f"reward_mode {spec!r} parses to no components")
            return terms

        self.reward_mode = reward_mode
        self.reward_terms = parse_reward_mode(reward_mode)

        # Forced switch after max green: None keeps the legacy behavior
        # (enabled iff elapsed green is part of the observation).
        self.force_switch_after_max_green = (
            self.use_elapsed_green
            if force_switch_after_max_green is None
            else force_switch_after_max_green
        )

        # ------------------------------------------------------------------
        # 2026-spec shared quantities (see "Reward and observation spec"):
        # all reset to 0 at episode reset (see reset()).
        # ------------------------------------------------------------------
        self.n_count_ema: float = 0.0        # N_bar; reward_t uses N_bar_{t-1}
        self.arrival_ema: list[float] = [0.0] * 4   # lambda_bar per approach W,N,E,S
        self._arrived_counts: list[int] = [0] * 4   # per-step arrival accumulation
        self._step_seconds: int = self.min_green    # yellow(if switch)+green
        self.steps_in_phase: int = 0
        self.previous_action: int | None = None
        self._episode_step_count: int = 0
        self.phase_idx: int = 0
        self.current_halting: float = 0.0    # H_t (end of step)
        self.current_count: float = 0.0      # N_t (end of step)
        # derived from the signal program at first reset (asserted):
        self.served_lanes: dict[int, set[str]] | None = None
        self.controlled_link_pairs: list[tuple[str, str]] | None = None

        # The lanes are in order as defined in the network file, changing the order tampers with the observation
        # The order is from west, north, east and south
        # The lanes order is from outermost(0) to innermost(2)
        self.lanes_to_observe = [
            "E0_0",
            "E0_1",
            "E0_2",
            "-E1_0",
            "-E1_1",
            "-E1_2",
            "-E2_0",
            "-E2_1",
            "-E2_2",
            "-E3_0",
            "-E3_1",
            "-E3_2",
        ]

        # for reward calculation
        self.last_waiting_time: float = 0
        # for information about vehicles
        # the last step implies the model's last step not the last simulation step (in this case)
        self.last_step_vehicle_count: float = 1  # to avoid NaN
        self.vehicle_count_up_to_last_step: float = 0

        # seconds the current green phase has been active (for the observation)
        self.elapsed_green: float = 0

        # longest green duration held for the current episode (across all
        # phases and per phase) - tracks whether the model retains a phase
        self.max_green_duration: float = 0
        self.max_green_duration_per_phase: list[float] = [
            0.0
        ] * POSSIBLE_TRAFFIC_LIGHT_CONFIGURATION

        self.mixed_regimes = mixed_regimes
        self.curriculum = curriculum
        self.curriculum_progress = curriculum_progress

        self.reset_if_percentage_stopped = reset_if_percentage_stopped

        # ------------------------------------------------------------------
        # Detector-noise knob (deployment robustness): sigma of multiplicative
        # Gaussian noise applied to the DETECTION-DERIVED observation features
        # (lane counts / halting counts / demand / arrival-rate EMA), emulating
        # a video object-detection pipeline. Controller-derived features
        # (phase one-hot, steps-in-phase) stay clean - the signal controller
        # always knows its own phase. 0.0 = off (default, exact sim counts).
        # ------------------------------------------------------------------
        self.obs_noise = float(obs_noise) if obs_noise else 0.0
        self._noise_rng = numpy.random.default_rng(seed)

        # reproducibility: seed controls route-file generation + SUMO RNG.
        # Each reset advances the seed so episodes vary, but the sequence is reproducible.
        self._seed = seed
        self._reset_count = 0

        if use_gui:
            sumoBinary = sumolib.checkBinary("sumo-gui")
        else:
            sumoBinary = sumolib.checkBinary("sumo")

        self.sumoBinary = sumoBinary
        self.connection_present = False
        self.generate_new_route_files = generate_new_route_files

        self.total_vehicle_count = 1  # to avoid division by zero
        self.vehicle_ids = set([])
        self.vehicle_ids_between_steps = set([])
        self.current_boundary_ids = set([])

        self.step_listener = StepListener(self)
        self.connection_label = f"conn_{self.connection_index}"
        self.connection_index += 1
        if "LIBSUMO_AS_TRACI" in os.environ and os.environ["LIBSUMO_AS_TRACI"] == "1":
            print(
                f"Using libsumo implementation as per the environment variable 'LIBSUMO_AS_TRACI':{os.environ['LIBSUMO_AS_TRACI']}"
            )
            self.libsumo_as_traci = True
            self.conn = traci
        else:
            self.libsumo_as_traci = False
            try:
                self.conn = traci.getConnection(self.connection_label)
            except Exception:
                self.conn = None
                self.connection_present = False

    def _build_observation(self, junction_with_lights: str) -> numpy.ndarray:
        """Build the observation in the layout selected by `obs_mode`.

        raw* layouts keep raw per-lane vehicle counts (2024-style); fraction*
        layouts use the per-lane fraction of the total + total count
        (scale-invariant shape). Phase index and elapsed green are appended
        only when the selected layout includes them.
        """
        lane_counts = [
            self.conn.lane.getLastStepVehicleNumber(lane)
            for lane in self.lanes_to_observe
        ]
        total = max(sum(lane_counts), 1)

        # 2026 spec: 25-dim halting-based observation, float32, clipped [0, 1]
        if self.is_spec25:
            _, lane_haltings = self._lane_stats()
            obs = numpy.zeros(25, dtype=numpy.float32)
            # 0-11: per-lane halting count
            for i, h in enumerate(lane_haltings):
                obs[i] = min(h / HALTING_OBS_SCALE, 1.0)
            # 12-15: current phase one-hot
            if 0 <= self.phase_idx < 4:
                obs[12 + self.phase_idx] = 1.0
            # 16: time in phase
            obs[16] = min(self.steps_in_phase, PHASE_STEPS_CAP) / PHASE_STEPS_CAP
            # 17-20: per-phase demand D_a over the served lanes of action a
            for a in range(4):
                demand = sum(
                    lane_haltings[self.lanes_to_observe.index(lane)]
                    for lane in self.served_lanes[a]
                )
                obs[17 + a] = min(demand / PHASE_DEMAND_SCALE, 1.0)
            # 21-24: arrival-rate EMA per approach
            for a in range(4):
                obs[21 + a] = min(self.arrival_ema[a] / ARRIVAL_RATE_SCALE, 1.0)
            return apply_detection_noise(
                obs, self.obs_noise, self.obs_mode, self._noise_rng
            )

        n_lanes = len(self.lanes_to_observe)
        lanes_observation = numpy.zeros(int(self.observation_size))
        i = n_lanes
        if self.use_fractions:
            for j, count in enumerate(lane_counts):
                lanes_observation[j] = count / total
            lanes_observation[i] = total
            i += 1
        else:
            for j, count in enumerate(lane_counts):
                lanes_observation[j] = count
        if self.use_phase:
            lanes_observation[i] = (
                self.conn.trafficlight.getPhase(junction_with_lights) // 2
            )
            i += 1
        if self.use_elapsed_green:
            lanes_observation[i] = self.elapsed_green
        return apply_detection_noise(
            lanes_observation, self.obs_noise, self.obs_mode, self._noise_rng
        )

    def step(self, action):
        if not self.libsumo_as_traci:
            traci.switch(self.connection_label)

        self.vehicle_count_up_to_last_step = self.total_vehicle_count

        if not self.connection_present:
            self.reset()

        terminated, truncated = False, False
        info = {}

        junction_with_lights = "J1"

        current_state = self.conn.trafficlight.getPhase(junction_with_lights)
        current_phase_index = current_state // 2  # green phases 0, 2, 4, 6 -> 0..3

        forced_switch = False
        info["forced_switch"] = False
        # force a switch when the phase would be held past max_green
        # (togglable via force_switch_after_max_green)
        if (
            self.force_switch_after_max_green
            and float(action) == current_state / 2
        ):  # dividing by 2 as green phases is 0, 2, 4, 6
            # holding the same phase past max_green is forbidden: force a switch
            if self.elapsed_green + self.min_green > self.max_green:
                action = (current_phase_index + 1) % POSSIBLE_TRAFFIC_LIGHT_CONFIGURATION
                forced_switch = True
                info["forced_switch"] = True

        # if it's the same phase, then don't turn on yellow light
        turn_yellow = True
        if (
            float(action) == current_state / 2
        ):  # dividing by 2 as green phases is 0, 2, 4, 6
            turn_yellow = False

        # Trying to turn on yellow light
        if turn_yellow:
            self.conn.trafficlight.setPhase(
                junction_with_lights, int(current_state + 1)
            )

            delta_yellow_time = 0
            while delta_yellow_time < self.yellow_time:

                # Remove if unnecessary
                # Testing if phase duration defined in *.net.xml takes precedence over the traci.setPhase()
                self.conn.trafficlight.setPhase(
                    junction_with_lights, int(current_state + 1)
                )

                self.conn.simulationStep()
                # 2026 spec: arrivals = vehicles inserted during this step,
                # read after every simulated second
                self._collect_arrivals()

                delta_yellow_time += 1

        # Setting the required phase
        self.conn.trafficlight.setPhase(junction_with_lights, int(action) * 2)

        delta_green_time = 0
        while delta_green_time < self.min_green:
            # Remove if unnecessary
            # Testing if phase duration defined in *.net.xml takes precedence over the traci.setPhase()
            self.conn.trafficlight.setPhase(junction_with_lights, int(action) * 2)

            self.conn.simulationStep()
            # 2026 spec: arrivals = vehicles inserted during this step,
            # read after every simulated second
            self._collect_arrivals()

            delta_green_time += 1

        # track how long the current green phase has been active
        if turn_yellow:
            # the phase being left was green for `elapsed_green` seconds
            self.max_green_duration = max(self.max_green_duration, self.elapsed_green)
            self.max_green_duration_per_phase[current_phase_index] = max(
                self.max_green_duration_per_phase[current_phase_index],
                self.elapsed_green,
            )
            self.elapsed_green = self.min_green  # switched -> new green just started
        else:
            self.elapsed_green += self.min_green  # held -> green continues

        current_simulation_time = self.getSimulationTime()
        if current_simulation_time > self.total_timesteps:
            truncated = True

        # ------------------------------------------------------------------
        # 2026-spec shared quantities, sampled at the end of the step and
        # updated BEFORE the observation is built:
        #   step_seconds = 10 s yellow (if switched) + 30 s green
        #   phase_idx    = getPhase("J1") // 2
        #   steps_in_phase += 1 if action == previous action else = 1
        #   lambda_hat   = 0.9*prev + 0.1*(arrivals_a / step_seconds)
        # ------------------------------------------------------------------
        self._step_seconds = (self.yellow_time if turn_yellow else 0) + self.min_green
        self.phase_idx = self.conn.trafficlight.getPhase(junction_with_lights) // 2
        if self.previous_action is not None and int(action) == self.previous_action:
            self.steps_in_phase += 1
        else:
            self.steps_in_phase = 1
        self.previous_action = int(action)
        for a in range(4):
            lam = self._arrived_counts[a] / max(1, self._step_seconds)
            self.arrival_ema[a] = (
                ARRIVAL_EMA_ALPHA * lam + (1.0 - ARRIVAL_EMA_ALPHA) * self.arrival_ema[a]
            )
        self._arrived_counts = [0] * 4  # fresh accumulation for the next step

        self.state = self._build_observation(junction_with_lights)

        # end-of-step state quantities used by the 2026-spec rewards
        lane_counts, lane_haltings = self._lane_stats()
        self.current_halting = sum(lane_haltings)   # H_t
        self.current_count = sum(lane_counts)        # N_t
        self._last_lane_haltings = lane_haltings

        self.last_step_vehicle_count = len(self.vehicle_ids_between_steps)
        self.current_waiting_time = self.calculate_waiting_time()

        # vehicles still on the approach lanes at the end of this action;
        # those observed earlier but not here anymore have crossed the intersection
        boundary_ids = set([])
        for lane in self.lanes_to_observe:
            boundary_ids.update(self.conn.lane.getLastStepVehicleIDs(lane))
        self.current_boundary_ids = boundary_ids

        reward = self.calculate_reward()
        if forced_switch:
            reward -= self.forced_switch_penalty
        if turn_yellow:
            reward -= self.switch_penalty
        waiting_times = self.calculate_waiting_times()
        max_waiting = max(waiting_times) if waiting_times else 0.0
        if max_waiting > self.anti_starvation_threshold:
            reward -= self.anti_starvation_penalty * (
                max_waiting - self.anti_starvation_threshold
            )
        # S2: smooth congestion pressure from the *fraction* of stopped vehicles.
        # Normalizing by the present vehicle count keeps the term density-invariant
        # (bounded in [0, 1]) so it never dwarfs the throughput signal at high
        # demand, and the >80% stopped reset handles genuine gridlock.
        stopped_fraction = self.calculate_stopped_count() / max(
            1, self.last_step_vehicle_count
        )
        reward -= self.queue_pressure_penalty * stopped_fraction

        # hard bound: stops any single action (e.g. an extreme starvation wait)
        # from producing a ±1000s reward that destabilizes advantage estimation
        reward = max(-self.reward_clip, min(self.reward_clip, reward))

        info["average_waiting_time"] = self.current_waiting_time / max(
            1, self.last_step_vehicle_count
        )
        info["waiting_time"] = self.current_waiting_time
        info["last_step_vehicle_count"] = self.last_step_vehicle_count
        info["vehicle_entered"] = (
            self.total_vehicle_count - self.vehicle_count_up_to_last_step
        )
        info["max_grn_duration"] = self.max_green_duration
        info["max_grn_phase_durn"] = self.max_green_duration_per_phase
        # 2026-spec diagnostics
        info["halting_count"] = self.current_halting
        info["total_count"] = self.current_count
        info["n_count_ema"] = self.n_count_ema

        # gridlock / excessive stopping ends the episode early: teach the agent
        # to avoid it with a strong one-off penalty (time-limit truncation is fine)
        if self.calculate_stopped_percentage() > self.reset_if_percentage_stopped:
            truncated = True
            reward -= self.early_truncation_penalty
            info["early_truncation"] = True
        else:
            info["early_truncation"] = False

        self.last_waiting_time = self.current_waiting_time  # for calculating difference

        # 2026 spec: N_bar is updated AFTER the step's reward is computed, so
        # reward_t was normalized by N_bar_{t-1}. N_bar_1 = N_1 (assignment).
        self._episode_step_count += 1
        if self._episode_step_count == 1:
            self.n_count_ema = self.current_count
        else:
            self.n_count_ema = (
                (1.0 - N_COUNT_EMA_ALPHA) * self.n_count_ema
                + N_COUNT_EMA_ALPHA * self.current_count
            )

        # only clear vehicle ids upto last step after successfully calculating the rewards
        self.step_listener.clear_last_step_vehicle_ids()

        return self.state, reward, terminated, truncated, info

    def getSimulationTime(self):
        return self.conn.simulation.getTime()

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None):

        # each reset advances the seed -> episodes vary, but the sequence is reproducible
        route_seed = None
        if self._seed is not None:
            route_seed = self._seed + self._reset_count
            self._reset_count += 1

        # reset per-episode green-duration statistics
        self.max_green_duration = 0.0
        self.max_green_duration_per_phase = [0.0] * POSSIBLE_TRAFFIC_LIGHT_CONFIGURATION

        if not self.libsumo_as_traci and self.connection_present:
            traci.switch(self.connection_label)

        if self.connection_present:
            # generating new route file each time
            # deleting previously created route files and saving in that same location.

            route_file_dir = str(self.route_file).rsplit(file_separator, 1)[0]

            SUMO_FILES = pathlib.Path(__file__).parents[0].joinpath("sumo-files")
            SMALL_MAP_DOUBLE_LANE = SUMO_FILES.joinpath(
                f"small-map-{TRAFFIC_INTERSECTION_TYPE}-lane"
            )

            if self.generate_new_route_files:
                # deleting old route file
                if (
                    self.route_file
                    != pathlib.Path(str(SMALL_MAP_DOUBLE_LANE) + ".rou.xml")
                    and self.route_file != self.passed_route_file
                ):
                    if exists(self.route_file):  # maybe deleted by other
                        try:
                            os.remove(self.route_file)
                        except:
                            print(f"Couldn't remove file {self.route_file}")

                # taking the return file path, as it might be already present and new one is generated
                route_kwargs = {
                    "intersection_type": TRAFFIC_INTERSECTION_TYPE,
                    "number_of_time_steps": self.total_timesteps,
                    "seed": route_seed,
                }
                if self.curriculum:
                    # shared progress: a multiprocessing.Value (training) or a
                    # plain float (eval/smoke); read .value when present
                    progress = getattr(self.curriculum_progress, "value", None)
                    if progress is None:
                        progress = self.curriculum_progress
                    weights, density = curriculum_profile(progress)
                    route_kwargs["curriculum"] = True
                    route_kwargs["base_weights"] = weights
                    route_kwargs["base_density"] = density
                elif self.mixed_regimes:
                    route_kwargs["regime"], route_kwargs["density"] = pick_profile(
                        route_seed
                    )
                new_route_file = generate_routefile(**route_kwargs)
                self.route_file = new_route_file

                # todo: keep track of the generated route file and delete it at the termination

            self.conn.close()
            self.connection_present = False

        sumo_cmd = [
            str(self.sumoBinary),
            "-n",
            str(self.network_file),
            "-r",
            str(self.route_file),
            "--waiting-time-memory",
            "10000",
            "--start",
            "--quit-on-end",
            "--time-to-teleport",
            "-1",  # This makes it so that the vehicles won't teleport
        ]
        if route_seed is not None:
            sumo_cmd += ["--seed", str(route_seed)]
        traci.start(sumo_cmd, label=self.connection_label)
        if not self.libsumo_as_traci:
            self.conn = traci.getConnection(self.connection_label)
        self.connection_present = True

        self.conn.addStepListener(self.step_listener)

        # 2026 spec: at reset, set the phase to 0 and zero all EMAs/steps
        self.conn.trafficlight.setPhase("J1", 0)
        self.phase_idx = 0
        self.steps_in_phase = 0
        self.previous_action = None
        self._episode_step_count = 0
        self.n_count_ema = 0.0
        self.arrival_ema = [0.0] * 4
        self._arrived_counts = [0] * 4
        # served-lane table + controlled links are derived once per process
        # (from the signal program) and asserted against the 2026 spec table
        if self.served_lanes is None:
            self._derive_signal_layout("J1")

        # for reward calculation
        self.last_waiting_time = 0
        self.current_waiting_time = 0
        self.total_vehicle_count = 1  # to avoid division by zero
        self.vehicle_ids = set([])
        self.vehicle_ids_between_steps = set([])
        self.current_boundary_ids = set([])

        # for information about vehicles
        self.last_step_vehicle_count: float = 1  # to avoid NaN
        self.vehicle_count_up_to_last_step: float = 0

        # fresh simulation -> no green phase has run yet
        self.elapsed_green: float = 0

        # setting the vehicle count on observing lane as observation (normalized)
        self.state = self._build_observation("J1")

        info = {}
        info["average_waiting_time"] = self.current_waiting_time / max(
            1, self.last_step_vehicle_count
        )
        info["waiting_time"] = self.current_waiting_time
        info["last_step_vehicle_count"] = self.last_step_vehicle_count
        info["vehicle_entered"] = (
            self.total_vehicle_count - self.vehicle_count_up_to_last_step
        )
        info["max_grn_duration"] = self.max_green_duration
        info["max_grn_phase_durn"] = self.max_green_duration_per_phase
        info["forced_switch"] = False
        info["early_truncation"] = False

        return (self.state, info)

    def calculate_waiting_times(self) -> list[float]:
        return [
            self.conn.vehicle.getAccumulatedWaitingTime(vehicle)
            for vehicle in self.vehicle_ids_between_steps
        ]

    def calculate_waiting_time(self) -> float:
        return sum(self.calculate_waiting_times())

    def calculate_max_waiting_time(self) -> float:
        waiting_times = self.calculate_waiting_times()
        return max(waiting_times) if waiting_times else 0.0

    def calculate_stopped_count(self) -> int:
        """Number of currently stopped vehicles (speed < 0.1, ~0.36 km/h)."""
        return sum(
            1
            for veh in self.vehicle_ids_between_steps
            if self.conn.vehicle.getSpeed(veh) < 0.1
        )

    def calculate_stopped_percentage(self) -> float:
        """
        Returns
        --------
        The percentage of currently stopped vehicles
        """
        return self.calculate_stopped_count() / max(
            1, len(self.vehicle_ids_between_steps)
        )

    def calculate_reward(self) -> float:
        """Weighted sum of the base rewards selected by `reward_mode`.

        reward_mode accepts a single component name or a '+'-joined spec with
        optional 'weight*' prefixes, e.g. 'waiting', 'waiting+0.5*emission',
        '1.0*emission+0.2*speed'.
        """
        component_fns = {
            "waiting": self.reward_on_average_waiting_time,
            "waiting_decrease": self.reward_on_decrease_in_waiting_time,
            "throughput_waiting": self.reward_on_throughput_and_waiting,
            "emission": self.reward_on_average_emission,
            "speed": self.reward_on_average_speed,
            "halting_norm": self.reward_on_halting_norm,
            "pressure_norm": self.reward_on_pressure_norm,
            "waiting_norm": self.reward_on_waiting_norm,
        }
        return sum(
            weight * component_fns[name]() for name, weight in self.reward_terms
        )

    def reward_on_decrease_in_waiting_time(self) -> float:
        """
        Reward based on difference in cumulative waiting time which is normalized based on total vehicle count
        """

        decrease_in_waiting_time = self.last_waiting_time - self.current_waiting_time
        vehicle_count = max(
            1, self.last_step_vehicle_count
        )  # setting a minimum value, to avoid NaNs

        return decrease_in_waiting_time / vehicle_count

    def reward_on_average_waiting_time(self) -> float:
        """
        reward based on waiting time per vehicle (negative i.e. less waiting time is good)
        """

        vehicle_count = max(
            1, self.last_step_vehicle_count
        )  # setting a minimum value, to avoid NaNs
        reward = -self.current_waiting_time / vehicle_count

        return reward

    def reward_on_throughput_and_waiting(self) -> float:
        """
        Dense, smooth reward scaled to ~+/-100.

        passing_percentage = fraction of vehicles observed on the approach lanes
        during this action that cleared the intersection by its end (teleport is
        disabled, so leaving the observed lanes means crossing J1 or finishing).

        normalized_waiting = average waiting time of present vehicles divided by
        the green duration (delta_time), so the whole term scales to roughly
        `100 * passing_percentage - average_waiting`.
        """

        vehicle_count = max(
            1, self.last_step_vehicle_count
        )  # setting a minimum value, to avoid NaNs

        crossed = len(self.vehicle_ids_between_steps) - len(
            self.vehicle_ids_between_steps.intersection(self.current_boundary_ids)
        )
        passing_percentage = crossed / vehicle_count
        average_waiting = self.current_waiting_time / vehicle_count
        normalized_waiting = average_waiting / self.delta_time

        return self.reward_scale * (
            self.passing_reward_weight * passing_percentage
            - self.waiting_time_reward_weight * normalized_waiting
        )

    def reward_on_average_emission(self) -> float:
        return (
            0.0
            if self.last_step_vehicle_count < 1
            else -numpy.mean(
                [
                    self.conn.vehicle.getCO2Emission(veh)
                    for veh in self.vehicle_ids_between_steps
                ]
            )
        )

    def reward_on_average_speed(self) -> float:
        return (
            0.0
            if self.last_step_vehicle_count < 1
            else numpy.mean(
                [
                    self.conn.vehicle.getSpeed(veh)
                    for veh in self.vehicle_ids_between_steps
                ]
            )
        )

    # ------------------------------------------------------------------
    # 2026-spec rewards: state quantities at the end of the step, normalized
    # by N_bar_{t-1} (the slow vehicle-count EMA, updated after the reward).
    # ------------------------------------------------------------------
    def reward_on_halting_norm(self) -> float:
        """Primary: r_t = -H_t / max(1, N_bar_{t-1})."""
        return -self.current_halting / max(1.0, self.n_count_ema)

    def reward_on_pressure_norm(self) -> float:
        """Comparison A: r_t = -|P_t| / max(1, N_bar_{t-1}), where
        P_t = sum over the controlled links of halting(in) - halting(out)."""
        pressure = 0
        for inlane, outlane in self.controlled_link_pairs:
            pressure += (
                self.conn.lane.getLastStepHaltingNumber(inlane)
                - self.conn.lane.getLastStepHaltingNumber(outlane)
            )
        return -abs(pressure) / max(1.0, self.n_count_ema)

    def reward_on_waiting_norm(self) -> float:
        """Comparison B: r_t = -Wt_t / max(1, N_bar_{t-1}), where Wt_t sums the
        CURRENT stopped time (getWaitingTime, never getAccumulatedWaitingTime)
        of the vehicles currently on LANES_IN."""
        total = 0.0
        for lane in self.lanes_to_observe:
            for veh in self.conn.lane.getLastStepVehicleIDs(lane):
                total += self.conn.vehicle.getWaitingTime(veh)
        return -total / max(1.0, self.n_count_ema)

    def _collect_arrivals(self) -> None:
        """Per simulated second: count vehicles inserted on each approach's
        first edge (getDepartedIDList + getRoadID, mapped E0->W, -E1->N,
        -E2->E, -E3->S). Accumulates into self._arrived_counts for the step."""
        for vid in self.conn.simulation.getDepartedIDList():
            try:
                edge = self.conn.vehicle.getRoadID(vid)
            except Exception:
                continue  # vehicle already gone (teleport/arrival within the second)
            for a, prefix in enumerate(APPROACH_EDGE_PREFIXES):
                if edge.startswith(prefix):
                    self._arrived_counts[a] += 1
                    break

    def _lane_stats(self) -> tuple[list[int], list[int]]:
        """Per-lane (vehicle count, halting count) over LANES_IN, in order."""
        counts, haltings = [], []
        for lane in self.lanes_to_observe:
            counts.append(self.conn.lane.getLastStepVehicleNumber(lane))
            haltings.append(self.conn.lane.getLastStepHaltingNumber(lane))
        return counts, haltings

    def _derive_signal_layout(self, junction: str) -> None:
        """Derive the served-lane table (green lanes per action, excluding the
        always-green index-0 lanes) from the signal program of `junction`, and
        assert it matches EXPECTED_SERVED_LANES from the 2026 spec. Also cache
        the controlled (inLane, outLane) pairs for the pressure reward."""
        links = self.conn.trafficlight.getControlledLinks(junction)
        current_program = self.conn.trafficlight.getProgram(junction)
        logics = self.conn.trafficlight.getAllProgramLogics(junction)
        logic = next(
            (l for l in logics if getattr(l, "programID", None) == current_program),
            logics[0] if logics else None,
        )
        if logic is None or len(logic.phases) < 2 * POSSIBLE_TRAFFIC_LIGHT_CONFIGURATION:
            raise RuntimeError(
                f"signal program of {junction} does not expose "
                f"{2 * POSSIBLE_TRAFFIC_LIGHT_CONFIGURATION} phases"
            )

        served = {}
        for a in range(POSSIBLE_TRAFFIC_LIGHT_CONFIGURATION):
            state = logic.phases[2 * a].state  # green phases are the even indices
            lanes = set()
            for j, ch in enumerate(state):
                if ch in ("G", "g") and j < len(links) and links[j]:
                    for link in links[j]:
                        inlane = link[0]
                        if inlane in self.lanes_to_observe and not inlane.endswith("_0"):
                            lanes.add(inlane)
            served[a] = lanes

        expected = {a: set(lanes) for a, lanes in EXPECTED_SERVED_LANES.items()}
        if served != expected:
            raise AssertionError(
                f"derived served-lane table {served} does not match the "
                f"2026 spec table {expected}"
            )
        self.served_lanes = served

        self.controlled_link_pairs = [
            (link[0], link[1]) for entry in links if entry for link in entry
        ]

    def composite_reward(self) -> float:

        reward = (
            self.reward_on_throughput_and_waiting()
            # + self.reward_on_decrease_in_waiting_time()
            # + self.reward_on_average_waiting_time()
            # + self.reward_on_average_emission()
            # + self.reward_on_average_speed()
        )

        return reward


class StepListener(traci.StepListener):

    def __init__(self, env: TrafficIntersectionEnvTripleLaneGUI) -> None:
        super().__init__()
        self.env = env
        self.env.total_vehicle_count = 0
        self.env.vehicle_ids = set([])
        self.env.vehicle_ids_between_steps = set([])

    def step(self, env=None):

        last_step_vehicle_ids = set([])

        for lane in self.env.lanes_to_observe:
            last_step_vehicle_ids.update(self.env.conn.lane.getLastStepVehicleIDs(lane))

        self.env.vehicle_ids.update(last_step_vehicle_ids)
        self.env.total_vehicle_count = len(self.env.vehicle_ids)

        self.env.vehicle_ids_between_steps.update(last_step_vehicle_ids)
        return True

    def clear_last_step_vehicle_ids(self):
        self.env.vehicle_ids_between_steps = set([])

    def cleanUp(self):
        return super().cleanUp()
