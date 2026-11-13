#! /bin/python

"""
This script is to test the working of trained model.
A lot of unnecessary code is here, remove the code for different intersection when not required or 
make it work for general intersection.

For now all the codes is bundled unordered, separated by if else statements.

For model.predict() the argument is an array of number of vehicles in lanes
    The order is west, north, east and south
    The lanes order is from outermost(0) to innermost(2)

    Example: [" E0_0", " E0_1", " E0_2",
              "-E1_0", "-E1_1", "-E1_2",
              "-E2_0", "-E2_1", "-E2_2",
              "-E3_0", "-E3_1", "-E3_2"]

"""


from __future__ import print_function
from __future__ import absolute_import

import os
import subprocess
import sys
import optparse
import time
import numpy

from setupLaneCounting import setupLaneCounting

from multiprocessing import Process, set_start_method

import torch

from sumo.tools import traci


# checking for sumo_home variable and exiting if it is not found
if "SUMO_HOME" in os.environ:
    tools = os.path.join(os.environ["SUMO_HOME"], "tools")
    sys.path.append(tools)
else:
    sys.exit("please declare environment variable 'SUMO_HOME'")

# observation encoding expected by the loaded model, tied to the code
# generation that trained it:
#   "v2026_09" -> [lane fractions, total, phase, elapsed]  (current)
#   "v2026_08" -> [raw lane counts, phase, elapsed]        (Aug-2026)
# models with obs_dim <= number of observed lanes get raw counts either way
OBS_LAYOUT = "v2026_09"

import sumo
import sumo.tools.sumolib as sumolib
from sumo.tools import traci

from stable_baselines3 import PPO

import sys
from pathlib import Path
import os

# model is enough for prediction so, environment isn't required.
# Place this code accordingly if environment is also required for additional training
"""
from custom_gym.envs.custom_env_dir import TrafficIntersectionEnvTripleLaneGUI
env = gym.make('TrafficIntersectionEnv{}LaneGUI-v1'.format(TRAFFIC_INTERSECTION_TYPE.capitalize()), sumocfg_file=sumocfg_file, network_file=net_file, route_file=route_file, use_gui=use_gui)
"""

# to change to project relative paths and properly resolve paths in different platforms
FILE = Path(__file__).resolve()
ROOT = FILE.parents[1]  # traffic-intersection-rl-environment-sumo root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative

# importing only after adding the file to path

# Using the same kind of route file generation as in training
# different total timesteps should produce some kind of randomness and generate different route file
# which probably wasn't used during training
from custom_gym.envs.custom_env_dir.generateRouteFile import generate_routefile

# 2026-spec constants (single source of truth: the env module)
from custom_gym.envs.custom_env_dir.TrafficIntersectionEnvTripleLaneGUI import (
    apply_detection_noise,
    APPROACH_EDGE_PREFIXES,
    EXPECTED_SERVED_LANES,
    HALTING_OBS_SCALE,
    PHASE_DEMAND_SCALE,
    ARRIVAL_RATE_SCALE,
    PHASE_STEPS_CAP,
    ARRIVAL_EMA_ALPHA,
)

# detector-noise sigma for the count-derived observation features
# (deployment robustness studies; 0 = exact sim counts)
OBS_NOISE = 0.0

# no-RL variant override: set by sweep.py to test different baseline controllers
#   None   -> default SUMO fixed cycle
#   "actuated" -> SUMO actuated control program
#   "fixed_60" -> fixed cycle 60s
#   "fixed_90" -> fixed cycle 90s
NO_RL_VARIANT = None

# constants
TRAFFIC_INTERSECTION_TYPE = "triple"
TOTAL_TIMESTEPS = 100000  # This is the sumo timestep which is somewhat independent of steps taken by model in simulation
# rather this decides the number of steps in the simulation
GENERATE_CUSTOM_ROUTE = False
LOG_TO_FILE = True  # generating log of lane vehicle stats
CONVERT_LOG_TO_CSV = True  # converting the generated log output to csv
RL_ON = True  # for turning rl on or off
BOTH_OUTPUTS = (
    True  # for running both rl and no rl mode and generate ouput on same data
)
LOG_WAITING_TIME = True  # for logging waiting time
LOG_PERCENTAGE_VEHICLE_PASSING = True  # for logging percentage vehicle passing

YELLOW_TIME = 10
MIN_GREEN_TIME = 30

# environment stuffs
time_to_teleport = (
    "-1"  # setting time to teleport to -1 makes it so that vehicles wont teleport
)
use_gui = True  # gui

# sumo stuffs
SUMO_DIRECTORY = Path(str(ROOT) + "/sumo-files").resolve()
net_file = Path(
    str(SUMO_DIRECTORY) + "/small-map-{}-lane.net.xml".format(TRAFFIC_INTERSECTION_TYPE)
).resolve()
route_file = Path(
    str(SUMO_DIRECTORY)
    + "/test-small-map-{}-lane.rou.xml".format(TRAFFIC_INTERSECTION_TYPE)
).resolve()
sumocfg_file = Path(
    str(SUMO_DIRECTORY) + "/small-map-{}-lane.sumocfg".format(TRAFFIC_INTERSECTION_TYPE)
).resolve()
additional_file_no_rl = Path(
    str(SUMO_DIRECTORY) + "/countlanes-triple-lanes.add.xml"
).resolve()
additional_file_rl = Path(
    str(SUMO_DIRECTORY) + "/copyof.countlanes-triple-lanes.add.xml"
).resolve()
logging_output_folder = Path(str(ROOT) + "/logging_outputs").resolve()


# path to save the model or load the model from
models_path = Path(str(ROOT) + "/models").resolve()

# Default to the most recent model; override with --model-path.
# Here, formatting is done as to create error if wrong model is selected
# as, there won't be same model trained at exact same time and upto same timesteps
default_model_dir = "2026-08-16 18_16_57.412396-TrafficIntersection-{}LaneGUI-ppo".format(TRAFFIC_INTERSECTION_TYPE.capitalize())
model_path = models_path.joinpath(default_model_dir, "best_model.zip").resolve()

model = None


def load_model(path: str | Path = model_path):
    """Load the PPO model from the given path (lazy, so --model-path takes effect)."""
    global model
    print(f"Loading model from {path}")
    model = PPO.load(str(path))


# ---------------------------------------------------------------------------
# No-RL controller implementations (no reinforcement learning required)
# These are evaluated as baselines against the RL agents.
# ---------------------------------------------------------------------------

# Lane order for triple intersection: 12 lanes total
LANES_IN = [
    "E0_0", "E0_1", "E0_2",   # West approach
    "-E1_0", "-E1_1", "-E1_2", # North approach
    "-E2_0", "-E2_1", "-E2_2", # East approach
    "-E3_0", "-E3_1", "-E3_2", # South approach
]

# Approach -> lanes mapping for pressure calculation
APPROACH_LANES_MAP = {
    "W": ["E0_0", "E0_1", "E0_2"],
    "N": ["-E1_0", "-E1_1", "-E1_2"],
    "E": ["-E2_0", "-E2_1", "-E2_2"],
    "S": ["-E3_0", "-E3_1", "-E3_2"],
}

# Phase -> served lanes mapping (which lanes get green during each phase)
# Phase 0: E0_1, E0_2, -E2_1, -E2_2 (West inner + East inner)
# Phase 1: -E1_1, -E1_2, -E3_1, -E3_2 (North inner + South inner)
# Phase 2: E0_0, E0_2, -E2_0, -E2_2 (West outer + East outer)
# Phase 3: -E1_0, -E1_2, -E3_0, -E3_2 (North outer + South outer)
PHASE_SERVED_LANES = {
    0: ["E0_1", "E0_2", "-E2_1", "-E2_2"],
    1: ["-E1_1", "-E1_2", "-E3_1", "-E3_2"],
    2: ["E0_0", "E0_2", "-E2_0", "-E2_2"],
    3: ["-E1_0", "-E1_2", "-E3_0", "-E3_2"],
}

# Max pressure: pressure = halting(incoming) - halting(outgoing) per phase
PHASE_LINKS = {
    0: (["E0_1", "E0_2"], ["-E2_1", "-E2_2"]),   # W incoming -> E outgoing
    1: (["-E1_1", "-E1_2"], ["-E3_1", "-E3_2"]), # N incoming -> S outgoing
    2: ["E0_0", "E0_2", "-E2_0", "-E2_2"],       # mixed
    3: ["-E1_0", "-E1_2", "-E3_0", "-E3_2"],     # mixed
}


def _get_lane_halting_counts(conn, lanes: list[str]) -> dict:
    """Get halting vehicle counts for given lanes."""
    counts = {}
    for lane in lanes:
        try:
            counts[lane] = traci.lane.getLastStepHaltingNumber(lane)
        except Exception:
            counts[lane] = 0
    return counts


def _get_approach_halting_counts(conn) -> dict:
    """Get total halting count per approach."""
    counts = {}
    for approach, lanes in APPROACH_LANES_MAP.items():
        total = 0
        for lane in lanes:
            try:
                total += traci.lane.getLastStepHaltingNumber(lane)
            except Exception:
                pass
        counts[approach] = total
    return counts


def _set_fixed_cycle_program(junction: str, cycle_seconds: int):
    """Set a fixed-cycle traffic light program with equal green splits.
    
    Args:
        junction: SUMO junction ID
        cycle_seconds: Total cycle length in seconds. Green = (cycle - 4*yellow)/4
    """
    yellow = YELLOW_TIME  # 10 seconds per yellow
    green_per_phase = max(5, (cycle_seconds - 4 * yellow) // 4)
    
    phases = []
    for p in range(4):
        # Green phase
        phases.append(traci.trafficlight.Phase(green_per_phase, "GGGrrrGGGrrrGGGrrr"))
        # Yellow phase
        phases.append(traci.trafficlight.Phase(yellow, "yyyyrrryyyy rrryyy"))
    
    try:
        logic = traci.trafficlight.Logic(
            id="custom_fixed",
            programID="custom_fixed",
            type=0,
            currentPhaseIndex=0,
            phases=phases
        )
        traci.trafficlight.setProgramLogics(junction, [logic])
        traci.trafficlight.setProgram(junction, "custom_fixed")
    except Exception as e:
        print(f"Warning: Could not set fixed cycle program: {e}")


def _apply_max_pressure(conn, junction: str, current_phase: int) -> int:
    """Apply max-pressure control: choose phase with max (incoming_halting - outgoing_halting).
    
    Returns the next phase index.
    """
    best_phase = current_phase
    best_pressure = -float('inf')
    
    for phase in range(4):
        try:
            incoming_lanes = PHASE_SERVED_LANES.get(phase, [])
            incoming_halting = sum(
                traci.lane.getLastStepHaltingNumber(lane) for lane in incoming_lanes
            )
            
            # Outgoing lanes are the opposing approach
            if phase == 0:  # W -> E
                outgoing_lanes = ["-E2_0", "-E2_1", "-E2_2"]
            elif phase == 1:  # N -> S
                outgoing_lanes = ["-E3_0", "-E3_1", "-E3_2"]
            elif phase == 2:  # E -> W (partial)
                outgoing_lanes = ["E0_0", "E0_1", "E0_2"]
            elif phase == 3:  # S -> N (partial)
                outgoing_lanes = ["-E1_0", "-E1_1", "-E1_2"]
            else:
                outgoing_lanes = []
            
            outgoing_halting = sum(
                traci.lane.getLastStepHaltingNumber(lane) for lane in outgoing_lanes
            )
            
            pressure = incoming_halting - outgoing_halting
            if pressure > best_pressure:
                best_pressure = pressure
                best_phase = phase
        except Exception:
            continue
    
    return best_phase


def _apply_longest_queue(conn, junction: str, current_phase: int) -> int:
    """Apply longest-queue-first control: switch to phase serving longest queue.
    
    Returns the next phase index.
    """
    best_phase = current_phase
    best_queue = -1
    
    for phase in range(4):
        try:
            lanes = PHASE_SERVED_LANES.get(phase, [])
            queue = sum(
                traci.lane.getLastStepHaltingNumber(lane) for lane in lanes
            )
            if queue > best_queue:
                best_queue = queue
                best_phase = phase
        except Exception:
            continue
    
    return best_phase


def _apply_no_rl_controller(conn, junction: str, current_phase: int, variant: str) -> int:
    """Apply the selected no-RL controller and return the next phase.
    
    Args:
        conn: traci connection
        junction: junction ID
        current_phase: current phase index (0-3)
        variant: controller variant string
    
    Returns:
        next phase index
    """
    if variant is None or variant == "default":
        # Default SUMO fixed cycle - keep current phase
        return current_phase
    
    elif variant == "fixed_30":
        _set_fixed_cycle_program(junction, 30)
        return current_phase
    
    elif variant == "fixed_60":
        _set_fixed_cycle_program(junction, 60)
        return current_phase
    
    elif variant == "fixed_90":
        _set_fixed_cycle_program(junction, 90)
        return current_phase
    
    elif variant == "fixed_120":
        _set_fixed_cycle_program(junction, 120)
        return current_phase
    
    elif variant == "max_pressure":
        return _apply_max_pressure(conn, junction, current_phase)
    
    elif variant == "longest_queue":
        return _apply_longest_queue(conn, junction, current_phase)
    
    else:
        return current_phase


def _spec_collect_arrivals(arrived: list) -> None:
    """Per simulated second: count vehicles inserted on each approach's first
    edge (getDepartedIDList + getRoadID, mapped E0->W, -E1->N, -E2->E, -E3->S).
    Mirrors TrafficIntersectionEnvTripleLaneGUI._collect_arrivals."""
    for vid in traci.simulation.getDepartedIDList():
        try:
            edge = traci.vehicle.getRoadID(vid)
        except Exception:
            continue  # vehicle already gone within the second
        for a, prefix in enumerate(APPROACH_EDGE_PREFIXES):
            if edge.startswith(prefix):
                arrived[a] += 1
                break


def _spec_build_observation(
    lanes_to_observe: list,
    obs_dim: int,
    arrival_ema: list,
    steps_in_phase: int,
    phase_idx: int,
) -> numpy.ndarray:
    """2026-spec 25-dim observation (float32, clipped to [0, 1]):
      0-11  halting count per lane        min(x/20, 1)
      12-15 current phase one-hot
      16    time in phase                 min(x, 4)/4
      17-20 per-phase demand D_a          min(D_a/40, 1)
      21-24 arrival-rate EMA per approach min(x/0.3, 1)
    Mirrors TrafficIntersectionEnvTripleLaneGUI._build_observation(spec25)."""
    obs = numpy.zeros(obs_dim, dtype=numpy.float32)
    for i, lane in enumerate(lanes_to_observe):
        h = traci.lane.getLastStepHaltingNumber(lane)
        obs[i] = min(h / HALTING_OBS_SCALE, 1.0)
    if 0 <= phase_idx < 4:
        obs[12 + phase_idx] = 1.0
    obs[16] = min(steps_in_phase, PHASE_STEPS_CAP) / PHASE_STEPS_CAP
    for a in range(4):
        demand = sum(
            traci.lane.getLastStepHaltingNumber(lane)
            for lane in EXPECTED_SERVED_LANES[a]
        )
        obs[17 + a] = min(demand / PHASE_DEMAND_SCALE, 1.0)
    for a in range(4):
        obs[21 + a] = min(arrival_ema[a] / ARRIVAL_RATE_SCALE, 1.0)
    return obs


def run(use_rl: bool = False, connection_label=None, unique_identifier: str | int = None, total_timesteps: int | None = None, approach_waiting_samples: dict | None = None, no_rl_variant: str | None = None):
    global LOG_TO_FILE, LOG_WAITING_TIME

    horizon = total_timesteps if total_timesteps is not None else TOTAL_TIMESTEPS
    time_spent_on_inference = 0
    step_listener = None
    # is libsumo isn't used
    if "LIBSUMO_AS_TRACI" not in os.environ or os.environ["LIBSUMO_AS_TRACI"] != "1":
        # choosing the given connection for traffic light switching
        if connection_label is not None:
            traci.switch(connection_label)

    undefined_intersection = False
    if LOG_TO_FILE and LOG_WAITING_TIME:
        output_file = (
            Path(
                str(logging_output_folder)
                + f"/log-output-{'rl' if use_rl else 'no-rl'}-{unique_identifier}.waiting-time.csv"
            )
            .resolve()
            .__str__()
        )
        print(f"Writing output to file {output_file}")
        with open(output_file, "w") as csv_file:
            csv_file.write("current_time,waiting_time\n")

        if TRAFFIC_INTERSECTION_TYPE == "single":
            lanes_to_observe = ["-E8_0", "-E9_0", "-E10_0", "E7_0"]
            junction_with_lights = "J9"
        elif TRAFFIC_INTERSECTION_TYPE == "double":
            lanes_to_observe = [
                    "E9_0, E9_1, E8_0, E8_1, -E10_0, -E10_1, -E11_0, -E11_1"
                ]
            junction_with_lights = "J11"
        elif TRAFFIC_INTERSECTION_TYPE == "triple":
                junction_with_lights = "J1"

                lanes_to_observe = [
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
        else:
            undefined_intersection = True
            print(f"The given intersection {TRAFFIC_INTERSECTION_TYPE} is undefined.")

    metric_env: None | MetricEnv = None
    step_listener: None | StepListener  = None

    if not undefined_intersection:
        metric_env = MetricEnv(lanes_to_observe=lanes_to_observe, conn=traci)
        step_listener = StepListener(metric_env, junction=junction_with_lights)

    step = 0
    if not use_rl:  # if rl is turned off the continue without intervention
        print("\n Reinforcement Learning is Off. \n")
        if use_gui:
            traci.poi.add(
                poiID="RL_Info",
                x=2292,
                y=-136.47,
                height=100,
                width=200,
                color=(255, 255, 255),
                imgFile=SUMO_DIRECTORY.joinpath("traditional_method.png")
                .resolve()
                .__str__(),
            )
        while step < horizon:
            if step == 0:  # setting the initial configuration
                if not undefined_intersection:
                    traci.trafficlight.setPhase(junction_with_lights, 4)
                    traci.addStepListener(step_listener)

                    # set no-RL variant: different baseline controllers
                    if NO_RL_VARIANT == "actuated":
                        try:
                            traci.trafficlight.setProgram(
                                junction_with_lights, "actuated"
                            )
                        except Exception:
                            pass  # fall back to default program
                    elif NO_RL_VARIANT == "fixed_60":
                        _set_fixed_cycle_program(junction_with_lights, 60)
                    elif NO_RL_VARIANT == "fixed_90":
                        _set_fixed_cycle_program(junction_with_lights, 90)

                traci.simulationStep()
                step = traci.simulation.getTime()
                continue


            if TRAFFIC_INTERSECTION_TYPE == "single":

                lanes_observation = numpy.zeros(lanes_to_observe.__len__())
                for i, lane in enumerate(lanes_to_observe):
                    lanes_observation[i] = traci.lane.getLastStepVehicleNumber(lane)

                while delta_yellow_time < YELLOW_TIME:
                    traci.simulationStep()
                    delta_yellow_time += 1

            elif TRAFFIC_INTERSECTION_TYPE == "double":

                lanes_observation = numpy.zeros(lanes_to_observe.__len__())
                for i, lane in enumerate(lanes_to_observe):
                    lanes_observation[i] = traci.lane.getLastStepVehicleNumber(lane)

                while delta_yellow_time < YELLOW_TIME:
                    traci.simulationStep()
                    delta_yellow_time += 1

            elif TRAFFIC_INTERSECTION_TYPE == "triple":

                lanes_observation = numpy.zeros(lanes_to_observe.__len__())
                for i, lane in enumerate(lanes_to_observe):
                    lanes_observation[i] = traci.lane.getLastStepVehicleNumber(lane)
                
                delta_yellow_time = 0
                while delta_yellow_time < YELLOW_TIME:
                    traci.simulationStep()
                    delta_yellow_time += 1

            # finding out waiting time
            if LOG_TO_FILE and LOG_WAITING_TIME and not undefined_intersection and metric_env is not None:
                waiting_time = metric_env.calculate_waiting_time()
                current_time = traci.simulation.getTime()
                
                with open(output_file, "a") as csv_file:
                    csv_file.write(f"{current_time},{waiting_time}\n")
                
                # per-approach waiting time for fairness metrics
                for approach, lanes in APPROACH_LANES.items():
                    approach_wait = sum(
                        traci.lane.getWaitingTime(lane) for lane in lanes
                    ) / len(lanes)
                    approach_waiting_samples[approach].append(approach_wait)
            
            # clearing the vehicle ids to keep proper track of vehicle ids between steps for waiting time calculation
            step_listener.clear_last_step_vehicle_ids()
            
            # Turning green light for the predefined period of time
            delta_green_time = 0
            effective_min_green = MIN_GREEN_TIME
            if NO_RL_VARIANT == "fixed_60":
                effective_min_green = 5   # 4*5 + 4*10 = 60s cycle
            elif NO_RL_VARIANT == "fixed_90":
                effective_min_green = 12  # 4*12 + 4*10 = 88s (~90s)
            elif NO_RL_VARIANT == "fixed_30":
                effective_min_green = 2   # 4*2 + 4*10 = 48s (~30s)
            elif NO_RL_VARIANT == "fixed_120":
                effective_min_green = 17  # 4*17 + 4*10 = 108s (~120s)
            elif NO_RL_VARIANT == "max_pressure":
                # For max_pressure, use shorter green to allow more switches
                effective_min_green = 10
            elif NO_RL_VARIANT == "longest_queue":
                effective_min_green = 10
            
            while delta_green_time < effective_min_green:
                traci.simulationStep()
                delta_green_time += 1

            # For dynamic controllers (max_pressure, longest_queue),
            # decide the next phase based on current traffic conditions
            if NO_RL_VARIANT in ("max_pressure", "longest_queue"):
                current_phase = traci.trafficlight.getPhase(junction_with_lights) // 2
                next_phase = _apply_no_rl_controller(
                    traci, junction_with_lights, current_phase, NO_RL_VARIANT
                )
                if next_phase != current_phase:
                    traci.trafficlight.setPhase(junction_with_lights, next_phase * 2)

            step = traci.simulation.getTime()
    else:
        if use_gui:
            traci.poi.add(
                poiID="RL_Info",
                x=2292,
                y=-136.47,
                height=100,
                width=200,
                color=(255, 255, 255),
                imgFile=SUMO_DIRECTORY.joinpath("reinforcement_learning.png")
                .resolve()
                .__str__(),
            )
        print("\n Reinforcement Learning is On. \n")

        # observation dimension comes from the loaded model:
        # old 2024 models were trained on lane counts only (12 for triple),
        # newer models also append phase index + elapsed green (14 for triple)
        obs_dim = int(model.observation_space.shape[0])
        elapsed_green = 0.0  # seconds the current green phase has been active

        # 2026-spec (spec25) observation state, mirrors the env:
        #   halting-based 25-dim obs + per-approach arrival-rate EMA + steps in phase
        is_spec25 = OBS_LAYOUT == "spec25" and obs_dim == 25
        spec_arrival_ema = [0.0] * 4
        spec_arrived = [0] * 4
        spec_steps_in_phase = 0
        spec_prev_action = None
        held_phase = False

        while step < horizon:
            if step == 0:  # setting the initial configuration

                if not undefined_intersection:
                    # spec25 models are trained from phase 0 (env reset behaviour)
                    traci.trafficlight.setPhase(
                        junction_with_lights, 0 if is_spec25 else 4
                    )
                    traci.addStepListener(step_listener)

                traci.simulationStep()
                if is_spec25:
                    _spec_collect_arrivals(spec_arrived)
                step = traci.simulation.getTime()
                continue
            current_state = None
            next_configuration = current_state  # Doing this so that next configuration is defined if none of the conditions is met

            if TRAFFIC_INTERSECTION_TYPE == "single":

                current_state = traci.trafficlight.getPhase(junction_with_lights)

                lanes_observation = numpy.zeros(lanes_to_observe.__len__())
                for i, lane in enumerate(lanes_to_observe):
                    lanes_observation[i] = traci.lane.getLastStepVehicleNumber(lane)

                before_prediction = time.time()
                next_configuration, _state = model.predict(
                    lanes_observation, deterministic=True
                )
                after_prediction = time.time()
                time_spent_on_inference += after_prediction - before_prediction

                if (
                    next_configuration == current_state / 2
                ):  # dividing by 2 as green phases is 0, 2, 4, 6
                    traci.trafficlight.setPhase(
                        junction_with_lights, int(current_state)
                    )
                else:
                    # Trying to turn on yellow light
                    delta_yellow_time = 0
                    traci.trafficlight.setPhase(
                        junction_with_lights, int(current_state + 1)
                    )
                    while delta_yellow_time < YELLOW_TIME:
                        traci.simulationStep()
                        delta_yellow_time += 1

            elif TRAFFIC_INTERSECTION_TYPE == "double":

                current_state = traci.trafficlight.getPhase(junction_with_lights)

                lanes_observation = numpy.zeros(lanes_to_observe.__len__())
                for i, lane in enumerate(lanes_to_observe):
                    lanes_observation[i] = traci.lane.getLastStepVehicleNumber(lane)

                before_prediction = time.time()
                next_configuration, _state = model.predict(
                    lanes_observation, deterministic=True
                )
                after_prediction = time.time()
                time_spent_on_inference += after_prediction - before_prediction

                if (
                    next_configuration == current_state / 2
                ):  # dividing by 2 as green phases is 0, 2, 4, 6
                    traci.trafficlight.setPhase(junction_with_lights, current_state)
                else:
                    # Trying to turn on yellow light
                    delta_yellow_time = 0
                    traci.trafficlight.setPhase(junction_with_lights, current_state + 1)
                    while delta_yellow_time < YELLOW_TIME:
                        traci.simulationStep()
                        delta_yellow_time += 1

            elif TRAFFIC_INTERSECTION_TYPE == "triple":

                current_state = traci.trafficlight.getPhase(junction_with_lights)

                n_lanes = lanes_to_observe.__len__()
                lane_counts = [
                    traci.lane.getLastStepVehicleNumber(lane)
                    for lane in lanes_to_observe
                ]
                if is_spec25:
                    lanes_observation = _spec_build_observation(
                        lanes_to_observe,
                        obs_dim,
                        spec_arrival_ema,
                        spec_steps_in_phase,
                        traci.trafficlight.getPhase(junction_with_lights) // 2,
                    )
                    lanes_observation = apply_detection_noise(
                        lanes_observation, OBS_NOISE, "spec25"
                    )
                else:
                    lanes_observation = numpy.zeros(obs_dim)
                    if obs_dim <= n_lanes:
                        for i, count in enumerate(lane_counts):
                            lanes_observation[i] = count
                    else:
                        total = max(sum(lane_counts), 1)
                        if OBS_LAYOUT == "v2026_08":
                            for i, count in enumerate(lane_counts):
                                lanes_observation[i] = count
                            lanes_observation[n_lanes] = current_state // 2
                            if obs_dim > n_lanes + 1:
                                lanes_observation[n_lanes + 1] = elapsed_green
                        else:
                            for i, count in enumerate(lane_counts):
                                lanes_observation[i] = count / total
                            lanes_observation[n_lanes] = total
                            lanes_observation[n_lanes + 1] = current_state // 2
                            if obs_dim > n_lanes + 2:
                                lanes_observation[n_lanes + 2] = elapsed_green

                if OBS_NOISE:
                    # detection noise on the count-derived features only;
                    # phase / elapsed / total are controller- or count-derived
                    if is_spec25:
                        mode = "spec25"
                    elif obs_dim <= n_lanes or OBS_LAYOUT == "v2026_08":
                        mode = "raw"
                    else:
                        mode = "fraction_total_phase"
                    lanes_observation = apply_detection_noise(
                        lanes_observation, OBS_NOISE, mode
                    )

                before_prediction = time.time()
                next_configuration, _state = model.predict(
                    lanes_observation, deterministic=True
                )
                after_prediction = time.time()
                time_spent_on_inference += after_prediction - before_prediction

                if (
                    next_configuration == current_state / 2
                ):  # dividing by 2 as green phases is 0, 2, 4, 6
                    traci.trafficlight.setPhase(junction_with_lights, current_state)
                    held_phase = True
                else:
                    # Trying to turn on yellow light
                    delta_yellow_time = 0
                    traci.trafficlight.setPhase(junction_with_lights, current_state + 1)
                    while delta_yellow_time < YELLOW_TIME:
                        traci.simulationStep()
                        if is_spec25:
                            _spec_collect_arrivals(spec_arrived)
                        delta_yellow_time += 1
                    held_phase = False
            else:
                undefined_intersection = True
                print(f"The given intersection {TRAFFIC_INTERSECTION_TYPE} is not defined.")

            # finding out waiting time
            if LOG_TO_FILE and LOG_WAITING_TIME and not undefined_intersection and metric_env is not None:
                waiting_time = metric_env.calculate_waiting_time()
                current_time = traci.simulation.getTime()

                with open(output_file, "a") as csv_file:
                    csv_file.write(f"{current_time},{waiting_time}\n")

                # per-approach waiting time for fairness metrics
                for approach, lanes in APPROACH_LANES.items():
                    approach_wait = sum(
                        traci.lane.getWaitingTime(lane) for lane in lanes
                    ) / len(lanes)
                    approach_waiting_samples[approach].append(approach_wait)

            # clearing the vehicle ids to keep proper track of vehicle ids between steps for waiting time calculation
            step_listener.clear_last_step_vehicle_ids()

            # Turning green light for the predefined period of time
            delta_green_time = 0
            traci.trafficlight.setPhase(
                junction_with_lights, int(next_configuration * 2)
            )
            while delta_green_time < MIN_GREEN_TIME:
                traci.simulationStep()
                if is_spec25:
                    _spec_collect_arrivals(spec_arrived)
                delta_green_time += 1

            # update the age of the current green phase for the next observation
            if TRAFFIC_INTERSECTION_TYPE == "triple" and not undefined_intersection:
                if held_phase:
                    elapsed_green += MIN_GREEN_TIME
                else:
                    elapsed_green = MIN_GREEN_TIME

            # 2026 spec: lambda-hat EMA (from this step's arrivals) and
            # steps-in-phase are updated at the end of the step, BEFORE the
            # next observation is built - mirrors the env
            if is_spec25:
                step_seconds = (0 if held_phase else YELLOW_TIME) + MIN_GREEN_TIME
                for a in range(4):
                    lam = spec_arrived[a] / max(1, step_seconds)
                    spec_arrival_ema[a] = (
                        ARRIVAL_EMA_ALPHA * lam
                        + (1.0 - ARRIVAL_EMA_ALPHA) * spec_arrival_ema[a]
                    )
                spec_arrived = [0] * 4
                if spec_prev_action is not None and int(next_configuration) == spec_prev_action:
                    spec_steps_in_phase += 1
                else:
                    spec_steps_in_phase = 1
                spec_prev_action = int(next_configuration)

            step = traci.simulation.getTime()
        if step >= horizon:
            print(f"Total time spend in inference by model: {time_spent_on_inference}")

    # write per-phase max green-duration statistics
    if (
        LOG_TO_FILE
        and LOG_WAITING_TIME
        and not undefined_intersection
        and step_listener is not None
    ):
        green_output_file = (
            output_file.rsplit(".waiting-time.csv", 1)[0] + ".green-duration.csv"
        )
        with open(green_output_file, "w") as f:
            f.write("phase,max_green_duration,switch_count\n")
            for phase in range(4):
                f.write(
                    f"{phase},{step_listener.max_green_per_phase[phase]},"
                    f"{step_listener.switch_count_per_phase[phase]}\n"
                )

        # write per-approach waiting time statistics for fairness
        approach_output_file = (
            output_file.rsplit(".waiting-time.csv", 1)[0] + ".approach-wait.csv"
        )
        with open(approach_output_file, "w") as f:
            f.write("approach,mean_waiting_time_s,max_waiting_time_s\n")
            for approach in ["W", "N", "E", "S"]:
                samples = approach_waiting_samples[approach]
                if samples:
                    mean_wait = sum(samples) / len(samples)
                    max_wait = max(samples)
                else:
                    mean_wait = 0.0
                    max_wait = 0.0
                f.write(f"{approach},{mean_wait:.4f},{max_wait:.4f}\n")



# Approach mapping: lane prefix → approach name
# LANES_IN order: E0_0, E0_1, E0_2 (W), -E1_0, -E1_1, -E1_2 (N), -E2_0, -E2_1, -E2_2 (E), -E3_0, -E3_1, -E3_2 (S)
APPROACH_LANES = {
    "W": ["E0_0", "E0_1", "E0_2"],
    "N": ["-E1_0", "-E1_1", "-E1_2"],
    "E": ["-E2_0", "-E2_1", "-E2_2"],
    "S": ["-E3_0", "-E3_1", "-E3_2"],
}


def start_logging(
    use_rl: bool,
    log_to_file: bool,
    convert_file_to_csv: bool = False,
    nogui: bool = True,
    unique_identifier: str | int = time.time(),
    log_percentage_vehicle_passing: bool = LOG_PERCENTAGE_VEHICLE_PASSING,
    total_timesteps: int = TOTAL_TIMESTEPS,
    traffic_intersection_type: str = TRAFFIC_INTERSECTION_TYPE,
    model_path: str | Path = model_path,
    route_file_path: str | Path | None = None,
    seed: int | None = None,
    no_rl_variant: str | None = None,
) -> Path | None:
    global net_file, route_file, sumocfg_file, additional_file_rl, additional_file_no_rl, logging_output_folder

    if route_file_path is not None:
        route_file = str(route_file_path)

    if log_to_file and log_percentage_vehicle_passing:
        output_file = (
            Path(
                str(logging_output_folder)
                + f"/log-output-{'rl' if use_rl else 'no-rl'}-{unique_identifier}.xml"
            )
            .resolve()
            .__str__()
        )

    # per-approach waiting time samples for fairness metrics
    approach_waiting_samples: dict[str, list[float]] = {a: [] for a in APPROACH_LANES}

    if log_to_file and log_percentage_vehicle_passing:
        output_file = (
            Path(
                str(logging_output_folder)
                + f"/log-output-{'rl' if use_rl else 'no-rl'}-{unique_identifier}.xml"
            )
            .resolve()
            .__str__()
        )

    # this script has been called from the command line. It will start sumo as a
    # server, then connect and run
    if nogui:
        sumoBinary = sumolib.checkBinary("sumo")
    else:
        sumoBinary = sumolib.checkBinary("sumo-gui")

    # Generating custom route file
    # the generated route file is random but follows same kind of vehicular flow during training
    if GENERATE_CUSTOM_ROUTE:
        route_file = generate_routefile(traffic_intersection_type, number_of_time_steps=total_timesteps)

    # Generating a additional file for logging
    if log_to_file and log_percentage_vehicle_passing:
        if not os.path.exists(logging_output_folder):
            os.mkdir(logging_output_folder)

        setupLaneCounting(
            begin=0,
            end=total_timesteps,
            trafficLightSwitchingTime=MIN_GREEN_TIME,
            yellowLightTime=YELLOW_TIME,
            outputFile=output_file,
            additionalFileGenerationPath=additional_file_rl
            if use_rl
            else additional_file_no_rl,
        )

    connection_label = (
        f"rl-{unique_identifier}" if use_rl else f"norl-{unique_identifier}"
    )

    # per-run tripinfo file: per-vehicle timeLoss/waitingTime for completed
    # trips -> the flow-based metrics (mean delay per vehicle, throughput).
    # write-unfinished also records vehicles still en route at horizon end
    # (arrival="-1") so gridlock can't hide behind fewer completed trips.
    tripinfo_file = Path(
        str(logging_output_folder)
        + f"/log-output-{'rl' if use_rl else 'no-rl'}-{unique_identifier}.tripinfo.xml"
    ).resolve().__str__()

    # this is the normal way of using traci. sumo is started as a
    # subprocess and then the python script connects and runs
    sumo_cmd = [
        sumoBinary,
        "-n",
        str(net_file),
        "-r",
        str(route_file),
        "--time-to-teleport",
        time_to_teleport,
        "--tripinfo-output",
        tripinfo_file,
        "--tripinfo-output.write-unfinished",
    ]
    if seed is not None:
        sumo_cmd += ["--seed", str(seed)]
    if log_to_file and log_percentage_vehicle_passing:
        sumo_cmd += ["-a", str(additional_file_rl if use_rl else additional_file_no_rl)]
        traci.start(sumo_cmd, label=connection_label)
    else:
        traci.start(sumo_cmd, label=connection_label)

    # load the model inside this process so --model-path (set in the parent)
    # is honored even under forkserver/spawn where the module is re-imported
    if use_rl:
        load_model(model_path)

    # Set the no-RL variant globally for the run() function
    global NO_RL_VARIANT
    NO_RL_VARIANT = no_rl_variant

    run(
        use_rl=use_rl,
        connection_label=connection_label,
        unique_identifier=unique_identifier,
        total_timesteps=total_timesteps,
        approach_waiting_samples=approach_waiting_samples,
        no_rl_variant=no_rl_variant,
    )

    if connection_label is not None and ("LIBSUMO_AS_TRACI" not in os.environ or os.environ["LIBSUMO_AS_TRACI"] != "1"):
        traci.switch(connection_label)
    traci.close()

    if log_percentage_vehicle_passing and convert_file_to_csv:
        convert_to_csv(output_file)

    return output_file if (log_to_file and log_percentage_vehicle_passing) else None


def convert_to_csv(filename: str):
    global LOG_TO_FILE, CONVERT_LOG_TO_CSV
    # this way is a bit hacky, but solves import error because of different modules
    if LOG_TO_FILE and CONVERT_LOG_TO_CSV:
        subprocess.call(
            [
                Path(str(tools))
                .joinpath("xml")
                .joinpath("xml2csv.py")
                .resolve()
                .__str__(),
                str(filename),
            ]
        )
        print(f"\nConverted output file {filename} to csv successfully.")


def get_options():
    optParser = optparse.OptionParser()
    optParser.add_option("--nogui", action="store_true",
                    default=False, help="run the commandline version of sumo")
    optParser.add_option("--logging-off", action="store_true",
                    default=False, help="Turn off logging")
    optParser.add_option("--log-waiting-time",action="store_true",
                    default=False, help="Turn on waiting time logging.")
    optParser.add_option("--log-percentage-vehicle-passing", action="store_true",
                    default=False, help="Turn on vehicle passing logging.")
    optParser.add_option("--convert-file-to-csv", action="store_true",
                    default=False, help="convert the created log xml file to csv")
    optParser.add_option("--turn-off-rl", action="store_true",
                    default=False, help="turn off the reinforcement learning inference and continue using only sumo")
    optParser.add_option("--generate-both-outputs", action="store_true",
                    default=False, help="generate both rl and no rl outputs with same id")
    optParser.add_option("--model-path", default=None,
                    help="path to the model .zip to use for RL inference (overrides the default)")
    optParser.add_option("--route-file", default=None,
                    help="path to the route .rou.xml to simulate (overrides the default test route)")
    optParser.add_option("--sim-steps", default=None, type="int",
                    help="number of SUMO timesteps to simulate (default %d)" % TOTAL_TIMESTEPS)
    options, args = optParser.parse_args()
    return options


def start(
    nogui=True,
    logging_off=False,
    log_waiting_time=False,
    log_percentage_vehicle_passing=False,
    convert_file_to_csv=True,
    turn_off_rl=False,
    generate_both_outputs=True,
    model_path=None,
    route_file=None,
    sim_steps=None,
):
    # for checking availability of gpu
    gpu_available = torch.cuda.is_available()

    if gpu_available:  # for use with gpu
        start_method = "spawn"
    else:
        start_method = "forkserver" if sys.platform == "linux" else "spawn"

    set_start_method(start_method)

    global LOG_TO_FILE, CONVERT_LOG_TO_CSV, RL_ON, BOTH_OUTPUTS, LOG_PERCENTAGE_VEHICLE_PASSING, LOG_WAITING_TIME

    if logging_off:
        LOG_TO_FILE = False
        LOG_PERCENTAGE_VEHICLE_PASSING = False
        LOG_WAITING_TIME = False
    else:
        LOG_PERCENTAGE_VEHICLE_PASSING = log_percentage_vehicle_passing
        LOG_WAITING_TIME = log_waiting_time

    if convert_file_to_csv:
        CONVERT_LOG_TO_CSV = True

    if turn_off_rl:
        RL_ON = False

    if generate_both_outputs:
        BOTH_OUTPUTS = True

    common_time = time.time()

    no_rl_kwargs = {
        "use_rl": False,
        "log_to_file": LOG_TO_FILE,
        "nogui": nogui,
        "unique_identifier": common_time,
        "convert_file_to_csv": convert_file_to_csv,
        "log_percentage_vehicle_passing": LOG_PERCENTAGE_VEHICLE_PASSING,
        "total_timesteps": sim_steps if sim_steps is not None else TOTAL_TIMESTEPS,
        "traffic_intersection_type": TRAFFIC_INTERSECTION_TYPE
    }

    rl_kwargs = no_rl_kwargs.copy()
    rl_kwargs["use_rl"] = True
    if model_path is not None:
        rl_kwargs["model_path"] = model_path
    if route_file is not None:
        rl_kwargs["route_file_path"] = route_file
        no_rl_kwargs["route_file_path"] = route_file

    if not os.path.exists(logging_output_folder):
        os.mkdir(logging_output_folder)

    if BOTH_OUTPUTS:
        rl_process = Process(group=None, target=start_logging, kwargs=rl_kwargs)
        rl_process.start()
        no_rl_process = Process(group=None, target=start_logging, kwargs=no_rl_kwargs)
        no_rl_process.start()

        if not rl_process.is_alive():
            print(f"RL logging has stopped, exit code {rl_process.exitcode}")

        if not no_rl_process.is_alive():
            print(f"No RL logging has stopped, exit code {no_rl_process.exitcode}")

        rl_process.join()
        no_rl_process.join()

    elif not turn_off_rl:
        output_file = start_logging(**rl_kwargs)

        if LOG_TO_FILE and log_percentage_vehicle_passing:
          if output_file is not None:
              print(f"Generation of {output_file} succeded!")
          else:
              print(f"Generation of CSV failed!")
    else:
        output_file = start_logging(**no_rl_kwargs)

        if LOG_TO_FILE and log_percentage_vehicle_passing:
          if output_file is not None:
              print(f"Generation of {output_file} succeded!")
          else:
              print(f"Generation of CSV failed!")


if __name__ == "__main__":
    options = get_options()
    print(options)

    start(**vars(options))


class MetricEnv():

    def __init__(self, lanes_to_observe, conn = traci):
        self.total_vehicle_count = 0
        self.vehicle_ids = set([])
        self.vehicle_ids_between_steps = set([])
        self.lanes_to_observe = lanes_to_observe
        self.conn = conn
    
    def calculate_waiting_time(self) -> float:
        waiting_time = 0
        for vehicle in self.vehicle_ids_between_steps:
            waiting_time += self.conn.vehicle.getAccumulatedWaitingTime(vehicle)
        return waiting_time
    

class StepListener(traci.StepListener):

    def __init__(self, env: MetricEnv, junction: str = "J1") -> None:
        super().__init__()
        self.env = env
        self.junction = junction
        # green-phase duration tracking: a transition leaving an even (green)
        # phase marks the end of that phase's green duration
        self._last_phase: int | None = None
        self._green_start: int = 0
        self.max_green_per_phase: list[float] = [0.0] * 4
        self.switch_count_per_phase: list[int] = [0] * 4

    def step(self, env=None):

        last_step_vehicle_ids = set([])

        for lane in self.env.lanes_to_observe:
            last_step_vehicle_ids.update(self.env.conn.lane.getLastStepVehicleIDs(lane))

        self.env.vehicle_ids.update(last_step_vehicle_ids)
        self.env.total_vehicle_count = len(self.env.vehicle_ids)

        self.env.vehicle_ids_between_steps.update(last_step_vehicle_ids)

        phase = int(self.env.conn.trafficlight.getPhase(self.junction))
        now = self.env.conn.simulation.getTime()
        if self._last_phase is not None and phase != self._last_phase:
            if self._last_phase % 2 == 0:  # leaving a green phase -> it just ended
                phase_index = self._last_phase // 2
                duration = now - self._green_start
                self.max_green_per_phase[phase_index] = max(
                    self.max_green_per_phase[phase_index], duration
                )
                self.switch_count_per_phase[phase_index] += 1
            if phase % 2 == 0:  # entering a green phase -> start the clock
                self._green_start = now
        elif self._last_phase is None and phase % 2 == 0:
            self._green_start = now
        self._last_phase = phase
        return True
    
    def clear_last_step_vehicle_ids(self):
        self.env.vehicle_ids_between_steps = set([])
        
    def cleanUp(self):
        return super().cleanUp()
