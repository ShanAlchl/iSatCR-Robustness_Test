import argparse
import copy
import csv
import os
import re
import subprocess
import sys
from pathlib import Path

import yaml

from mdp_attacks import resolve_state_observation_attack_profile


STEP_PATTERN = re.compile(r"^====== step (\d+) ======$")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run clean and state-observation-attack experiments and summarize final metrics."
    )
    parser.add_argument("--config", required=True, help="Base YAML config path.")
    parser.add_argument(
        "--output-dir",
        default=os.path.join(".", "robustness_runs"),
        help="Directory for generated configs, logs, and summary CSV.",
    )
    parser.add_argument(
        "--attack-types",
        nargs="+",
        default=["clean", "fgsm", "pgd", "gaussian", "dropout", "mixed"],
        help="Attack types to evaluate.",
    )
    parser.add_argument(
        "--levels",
        nargs="+",
        type=int,
        default=[1],
        help="Attack levels to use for non-clean attacks. Current project only uses 0 (off) and 1 (on).",
    )
    parser.add_argument(
        "--disable-visualize",
        action="store_true",
        help="Force all generated configs to set environment.visualize=false.",
    )
    parser.add_argument(
        "--rewrite-training-paths",
        action="store_true",
        help=(
            "Rewrite training output paths such as agent.model_path and "
            "agent.independent_model_dir into the output directory. "
            "By default these paths are preserved from the base YAML."
        ),
    )
    return parser.parse_args()


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as file:
        return yaml.load(file, Loader=yaml.FullLoader)


def dump_yaml(path, payload):
    with open(path, "w", encoding="utf-8") as file:
        yaml.dump(payload, file, allow_unicode=True, sort_keys=False)


def sanitize_name(value):
    sanitized = str(value).strip()
    for token in ('\\', '/', ':', '*', '?', '"', '<', '>', '|', ' '):
        sanitized = sanitized.replace(token, "_")
    return sanitized


def build_variant_name(attack_type, level):
    if attack_type == "clean":
        return "clean"
    return f"{sanitize_name(attack_type)}_level_{int(level)}"


def resolve_agent_input_paths(config, base_config_dir):
    agent_config = config.get("agent", {})
    project_root = Path(__file__).resolve().parent
    for key in ("model_path", "bootstrap_model_path", "independent_model_dir"):
        value = agent_config.get(key)
        if not value:
            continue
        if os.path.isabs(value):
            continue

        config_relative_path = os.path.normpath(os.path.join(str(base_config_dir), value))
        project_relative_path = os.path.normpath(os.path.join(str(project_root), value))

        if os.path.exists(config_relative_path):
            agent_config[key] = config_relative_path
        elif os.path.exists(project_relative_path):
            agent_config[key] = project_relative_path
        else:
            agent_config[key] = project_relative_path


def isolate_training_paths(config, output_dir, variant_name):
    phase = str(config["general"].get("phase", "train")).strip().lower()
    if phase == "test":
        return

    agent_config = config.get("agent", {})
    sharing_mode = str(agent_config.get("agent_sharing_mode", "shared")).strip().lower()
    model_path = agent_config.get("model_path")
    if model_path and sharing_mode != "independent":
        model_root, model_ext = os.path.splitext(model_path)
        if model_ext:
            agent_config["model_path"] = os.path.join(output_dir, "model_weights", f"{variant_name}{model_ext}")
        else:
            agent_config["model_path"] = os.path.join(output_dir, "model_weights", variant_name)

    independent_model_dir = agent_config.get("independent_model_dir")
    if sharing_mode == "independent" or independent_model_dir:
        agent_config["independent_model_dir"] = os.path.join(
            output_dir,
            "model_weights",
            f"{variant_name}_independent",
        )


def override_attack_config(config, attack_type, level):
    environment = config["environment"]
    if attack_type == "clean":
        resolved_profile = resolve_state_observation_attack_profile(0)
    else:
        resolved_profile = resolve_state_observation_attack_profile(
            {
                "enabled": True,
                "attack_type": attack_type,
                "level": int(level),
            }
        )
    environment["StateObservationAttack"] = resolved_profile
    environment["StateObservationAttack_level"] = int(resolved_profile.get("level", 0))
    environment["StateObservationAttack_type"] = resolved_profile.get("attack_type", "pgd")


def override_output_paths(config, variant_name):
    environment = config["environment"]
    environment["SaveTrainingData"] = f"{variant_name}.txt"
    if environment.get("SaveActionLog", False):
        environment["SaveActionLog"] = True


def parse_metric_value(raw_value):
    raw_value = raw_value.strip()
    if raw_value == "None":
        return None
    if raw_value.endswith("%"):
        return float(raw_value[:-1].strip()) / 100.0
    if raw_value.endswith(" Mbps"):
        return float(raw_value[:-5].strip())
    if raw_value.endswith(" ms"):
        return float(raw_value[:-3].strip())
    if raw_value.endswith(" seconds"):
        return float(raw_value[:-8].strip())
    if raw_value.endswith(" hops"):
        return float(raw_value[:-4].strip())
    return float(raw_value)


def parse_final_metrics(log_path):
    if not log_path.exists():
        return {}

    current_block = None
    final_block = None
    with log_path.open("r", encoding="utf-8") as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line:
                continue
            if STEP_PATTERN.match(line):
                if current_block is not None:
                    final_block = current_block
                current_block = {}
                continue
            if current_block is None or ":" not in line:
                continue
            label, raw_value = line.split(":", 1)
            try:
                current_block[label.strip()] = parse_metric_value(raw_value)
            except ValueError:
                continue
    if current_block is not None:
        final_block = current_block
    return final_block or {}


def build_variants(attack_types, levels):
    variants = []
    for attack_type in attack_types:
        if attack_type == "clean":
            variants.append(("clean", 0))
            continue
        for level in levels:
            variants.append((attack_type, int(level)))
    return variants


def compute_delta(clean_value, attack_value):
    if clean_value is None or attack_value is None:
        return None, None
    delta = attack_value - clean_value
    ratio = None if clean_value == 0 else delta / abs(clean_value)
    return delta, ratio


def main():
    args = parse_args()
    base_config_path = Path(args.config).resolve()
    output_dir = Path(args.output_dir).resolve()
    config_dir = output_dir / "configs"
    log_dir = output_dir / "logs"
    config_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    base_config = load_yaml(base_config_path)
    base_phase = str(base_config.get("general", {}).get("phase", "train")).strip().lower()
    if base_phase == "train":
        print(
            "[note] base config uses general.phase=train. These variants compare continued training under attack, "
            "not fixed-policy robustness. If you want to measure direct degradation from the same pretrained model, "
            "switch the base YAML to general.phase=test."
        )
    resolve_agent_input_paths(base_config, base_config_path.parent)
    base_agent_config = copy.deepcopy(base_config.get("agent", {}))
    variants = build_variants(args.attack_types, args.levels)
    rows = []
    clean_metrics = None

    for attack_type, level in variants:
        variant_name = build_variant_name(attack_type, level)
        variant_config = copy.deepcopy(base_config)
        if args.disable_visualize:
            variant_config["environment"]["visualize"] = False
        override_attack_config(variant_config, attack_type, level)
        override_output_paths(variant_config, variant_name)
        isolate_training_paths(variant_config, str(output_dir), variant_name)
        if not args.rewrite_training_paths:
            agent_config = variant_config.get("agent", {})
            sharing_mode = str(agent_config.get("agent_sharing_mode", "shared")).strip().lower()
            if sharing_mode != "independent":
                for key in ("model_path", "bootstrap_model_path", "independent_model_dir"):
                    if key in base_agent_config:
                        agent_config[key] = base_agent_config[key]

        config_path = config_dir / f"{variant_name}.yaml"
        dump_yaml(config_path, variant_config)

        print(f"[run] {variant_name}")
        subprocess.run(
            [sys.executable, str(Path(__file__).with_name("PRC.py")), "--config", str(config_path)],
            check=True,
        )

        log_path = Path("training_process_data") / variant_config["environment"]["SaveTrainingData"]
        final_metrics = parse_final_metrics(log_path)
        row = {
            "variant": variant_name,
            "attack_type": attack_type,
            "level": level,
            "log_path": str(log_path),
        }
        row.update(final_metrics)
        rows.append(row)
        if attack_type == "clean":
            clean_metrics = final_metrics

    if clean_metrics is not None:
        for row in rows:
            if row["attack_type"] == "clean":
                continue
            for metric_name in (
                "PacketLossRate",
                "NetworkThroughput",
                "AverageE2eDelay",
                "AverageHopCount",
                "CumulativeReward",
                "AverageEndingReward",
                "StateAttackDecisionBiasRate",
            ):
                delta, ratio = compute_delta(clean_metrics.get(metric_name), row.get(metric_name))
                row[f"{metric_name}_delta"] = delta
                row[f"{metric_name}_degradation_ratio"] = ratio

    all_columns = []
    for row in rows:
        for key in row.keys():
            if key not in all_columns:
                all_columns.append(key)

    summary_path = output_dir / "summary.csv"
    with summary_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=all_columns)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[done] summary saved to {summary_path}")


if __name__ == "__main__":
    main()
