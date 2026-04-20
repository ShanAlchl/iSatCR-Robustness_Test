import argparse
import os
import random
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import torch
import yaml


def parse_args():
    parser = argparse.ArgumentParser(description="Run the satellite simulation with specified configuration file.")
    parser.add_argument(
        "--config",
        type=str,
        default=os.path.join("train", "train_NewDDQN_dueling_shuffle.yaml"),
        help="Path to the configuration YAML file (default: train/train_NewDDQN_dueling_shuffle.yaml)",
    )
    return parser.parse_args()


def load_config(path):
    with open(path, "r", encoding="utf8") as file:
        return yaml.load(file, Loader=yaml.FullLoader)


def get_current_beijing_time_str():
    return datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M:%S")


def normalize_phase(phase_value):
    phase = str(phase_value).strip().lower()
    supported_phases = {"train", "test", "load"}
    if phase not in supported_phases:
        raise ValueError(f"Unsupported phase '{phase_value}'. Expected one of: {sorted(supported_phases)}")
    if phase == "load":
        print("Phase alias 'load' detected; treating it as 'train'.")
        return "train"
    return phase


def list_constellation_tle_paths():
    satellite_data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Satellite_Data")
    tle_filepaths = sorted(
        os.path.join(satellite_data_dir, filename)
        for filename in os.listdir(satellite_data_dir)
        if filename.lower().endswith(".txt")
    )
    if len(tle_filepaths) != 5:
        raise ValueError(
            f"Expected exactly 5 constellation TLE files in Satellite_Data, found {len(tle_filepaths)}"
        )
    return tle_filepaths


def resolve_environment_tle_path(config):
    env_config = config["environment"]
    constellation_config = env_config.get("ConstellationConfig")
    if constellation_config is None:
        raise ValueError("ConstellationConfig must be defined in the config file")
    tle_filepaths = list_constellation_tle_paths()
    tle_filepath = tle_filepaths[int(constellation_config)]
    env_config["tle_filepath"] = tle_filepath
    return tle_filepath


def resolve_environment_traffic_profile(config):
    env_config = config["environment"]
    traffic_profile = env_config.get("TrafficProfile")
    if traffic_profile is None:
        return None

    normalized_profile = str(traffic_profile).strip().lower()
    traffic_profiles = env_config["TrafficProfiles"]
    env_config["TrafficProfile"] = normalized_profile
    env_config.update(traffic_profiles[normalized_profile])
    return normalized_profile


def resolve_agent_paths(config, config_path):
    config_dir = os.path.dirname(os.path.abspath(config_path))
    project_root = os.path.dirname(os.path.abspath(__file__))
    agent_config = config.get("agent", {})
    for key in ("model_path", "bootstrap_model_path", "independent_model_dir"):
        value = agent_config.get(key)
        if not value:
            continue
        if os.path.isabs(value):
            continue

        config_relative_path = os.path.normpath(os.path.join(config_dir, value))
        project_relative_path = os.path.normpath(os.path.join(project_root, value))

        if os.path.exists(config_relative_path):
            agent_config[key] = config_relative_path
        elif os.path.exists(project_relative_path):
            agent_config[key] = project_relative_path
        elif key == "bootstrap_model_path":
            agent_config[key] = project_relative_path
        else:
            agent_config[key] = project_relative_path


def resolve_state_observation_attack_config(config):
    env_config = config["environment"]
    simple_level = int(env_config.get("StateObservationAttack_level", 0))
    simple_attack_type = env_config.get("StateObservationAttack_type")
    if simple_attack_type is not None:
        return {
            "enabled": simple_level > 0,
            "level": simple_level,
            "attack_type": simple_attack_type,
        }

    attack_config = env_config.get("StateObservationAttack")
    if attack_config is not None:
        return dict(attack_config)
    return simple_level


args = parse_args()
config = load_config(args.config)
config["general"]["begin_time"] = get_current_beijing_time_str()
resolve_environment_tle_path(config)
resolve_environment_traffic_profile(config)
resolve_agent_paths(config, args.config)

random.seed(config["general"]["random_seed"])
torch.manual_seed(config["general"]["random_seed"])
np.random.seed(config["general"]["random_seed"])
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(config["general"]["random_seed"])

from RL_environment_for_computing import SatelliteEnv
from Base_Agents import DDQN_Agent, SatelliteAgentManager, ShuffleEx, cal_agent_dim
from mdp_attacks import install_state_observation_attack, resolve_state_observation_attack_profile


phase = normalize_phase(config["general"]["phase"])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
mode = config["agent"]["mode"]
agent_sharing_mode = str(config["agent"].get("agent_sharing_mode", "shared")).strip().lower()
if "DQN" not in mode:
    raise ValueError(
        f"Current project only keeps the DDQN agent path. Unsupported agent mode: {mode}"
    )

state_dim, action_dim, state_mask = cal_agent_dim(
    neighbors_dim=config["agent"]["neighbors_dim"],
    edges_dim=config["agent"]["edges_dim"],
    distance_dim=config["agent"]["distance_dim"],
    mission_dim=config["agent"]["mission_dim"],
    current_dim=config["agent"]["current_dim"],
    action_dim=config["agent"]["action_dim"],
)
agent_kwargs = dict(
    state_dim=state_dim,
    hidden_dim=config["agent"]["hidden_dim"],
    action_dim=action_dim,
    buffer_length=config["agent"]["buffer_length"],
    batch_size=config["agent"]["batch_size"],
    gamma=config["agent"]["gamma"],
    device=device,
    q_mask=config["agent"]["q_mask"],
    activation=config["agent"]["activation"],
    hidden_layers=config["agent"]["hidden_layers"],
    dueling=config["agent"]["dueling"],
    learning_rate=config["agent"]["learning_rate"],
    repeat=config["agent"]["repeat"],
    shuffle_func=ShuffleEx(state_mask).shuffle if config["agent"]["shuffle"] else None,
)
agent_manager = SatelliteAgentManager(
    agent_class=DDQN_Agent,
    agent_kwargs=agent_kwargs,
    sharing_mode=agent_sharing_mode,
    phase=phase,
    model_path=config["agent"]["model_path"],
    bootstrap_model_path=config["agent"].get("bootstrap_model_path"),
    independent_model_dir=config["agent"].get("independent_model_dir"),
)


attack_config = resolve_state_observation_attack_config(config)
attack_profile = resolve_state_observation_attack_profile(attack_config)
if attack_profile.get("enabled", False):
    attack_profile = install_state_observation_attack(attack_config)
    print(
        "State observation attack enabled:",
        {
            "level": attack_profile.get("level", 0),
            "attack_type": attack_profile.get("attack_type", "pgd"),
            "epsilon": attack_profile.get("epsilon", 0.0),
            "pgd_steps": attack_profile.get("pgd_steps", 0),
            "step_size": attack_profile.get("step_size", 0.0),
            "random_restarts": attack_profile.get("random_restarts", 0),
            "top_k_targets": attack_profile.get("top_k_targets", 0),
            "apply_probability": attack_profile.get("apply_probability", 0.0),
            "gaussian_sigma": attack_profile.get("gaussian_sigma", 0.0),
            "dropout_ratio": attack_profile.get("dropout_ratio", 0.0),
            "mixed_attack_types": attack_profile.get("mixed_attack_types", []),
        },
    )
    if phase == "train":
        print(
            "Note: attack is enabled while phase=train, so this run measures continued training under perturbed "
            "observations rather than fixed-policy robustness. To observe direct performance degradation from the "
            "same pretrained policy, run with general.phase=test."
        )


shared_q_net = None
if agent_sharing_mode == "shared":
    shared_q_net = agent_manager.get_shared_q_net()

env = SatelliteEnv(
    mode=config["agent"]["mode"],
    select_mode=config["general"]["select_mode"],
    q_net=shared_q_net,
    discount_factor=config["agent"].get("gamma", 1.0),
    epsilon=config["general"]["epsilon"],
    reward_factors=config["general"]["reward_factors"],
    device=device,
    MissionPossibility=config["environment"]["MissionPossibility"],
    PoissonRate=config["environment"]["PoissonRate"],
    PacketGenerationInterval=config["environment"]["PacketGenerationInterval"],
    DomputingDemandFactor=config["environment"]["DomputingDemandFactor"],
    DomputingDemandFactor_2=config["environment"]["DomputingDemandFactor_2"],
    SizeAfterComputingFactor=config["environment"]["SizeAfterComputingFactor"],
    SizeAfterComputing_1=config["environment"]["SizeAfterComputing_1"],
    begin_time=config["general"]["begin_time"],
    end_time=None,
    time_stride=config["general"]["time_stride"],
    tle_filepath=config["environment"]["tle_filepath"],
    SODFilePath=config["environment"]["SODFilePath"],
    MeanIntervalTime=config["environment"]["MeanIntervalTime"],
    memory=config["environment"]["memory"],
    ComputingAbility=config["environment"]["ComputingAbility"],
    TransmissionRate=config["environment"]["TransmissionRate"],
    DownlinkRate=config["environment"]["DownlinkRate"],
    DownstreamDelays=config["environment"]["DownstreamDelays"],
    PacketSizeRange=config["environment"]["PacketSizeRange"],
    PacketSizeMean=config["environment"].get("PacketSizeMean"),
    PacketSizeStd=config["environment"].get("PacketSizeStd"),
    StateUpdatePeriod=config["environment"]["StateUpdatePeriod"],
    print_cycle=config["general"]["print_cycle"],
    DelCycle=config["environment"]["DelCycle"],
    visualize=config["environment"]["visualize"],
    PrintInfo=config["environment"]["PrintInfo"],
    ShowDetail=config["environment"]["ShowDetail"],
    SaveLog=config["environment"]["SaveLog"],
    DegradedEdgeRatio=config["environment"]["DegradedEdgeRatio"],
    RandomNodesDel=config["environment"]["RandomNodesDel"],
    UpdateCycle=config["environment"]["UpdateCycle"],
    SaveTrainingData=config["environment"]["SaveTrainingData"],
    SaveActionLog=config["environment"].get("SaveActionLog", True),
    ElevationAngle=config["environment"]["ElevationAngle"],
    pole=config["environment"]["pole"],
    EdgeBandwidthMeanDecreaseRatio=config["environment"].get("EdgeBandwidthMeanDecreaseRatio", 1.0),
    EdgeBandwidthDecreaseStd=config["environment"].get("EdgeBandwidthDecreaseStd", 0.0),
    EdgeDisconnectRatio=config["environment"].get("EdgeDisconnectRatio", 0.0),
    ExportPositionData=config["environment"].get("ExportPositionData", False),
    PositionDataDir=config["environment"].get("PositionDataDir", "./Position_Data"),
    PositionDataCacheSize=config["environment"].get("PositionDataCacheSize", 120),
    agent_manager=agent_manager,
    agent_sharing_mode=agent_sharing_mode,
    constellation_id=config["environment"].get("ConstellationConfig"),
)

begin_time = config["general"]["begin_time"]
time_stride = config["general"]["time_stride"]
rounds = config["general"]["rounds"]
skip_time = config["general"]["skip_time"]
duration = config["general"]["duration"]
epsilon = config["general"]["epsilon"]
min_epsilon = config["general"]["min_epsilon"]
epsilon_decay = config["general"]["epsilon_decay"]

if phase == "test":
    epsilon = 0

total_steps = int(duration / time_stride)

for _round_index in range(rounds):
    env.reset(begin_time)
    for t in range(total_steps):
        experiences = env.step(epsilon)
        if t == total_steps:
            env.render()
        if phase == "train":
            epsilon = max(min_epsilon, epsilon * epsilon_decay)
            agent_manager.update(experiences)
            if (t + 1) % int(config["agent"]["UpdateCycle"]) == 0:
                agent_manager.target_update()
                agent_manager.save_model()
    begin_time = env.add_time_to_str(begin_time, skip_time)
