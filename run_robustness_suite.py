import argparse
import copy
import csv
import math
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
        description=(
            "Run clean and state-observation-attack experiments across multiple random seeds, "
            "then summarize the last-N-step window metrics."
        )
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
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help=(
            "Explicit random seeds to run. If omitted, seeds are generated from the base config "
            "random_seed and --seed-count."
        ),
    )
    parser.add_argument(
        "--seed-count",
        type=int,
        default=5,
        help="Number of consecutive seeds to run when --seeds is not provided.",
    )
    parser.add_argument(
        "--summary-window-steps",
        type=int,
        default=100,
        help=(
            "Use metric blocks whose step is greater than final_step - this value. "
            "With duration=1000 and print_cycle=5, the default summarizes steps 905..1000."
        ),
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


def override_output_paths(config, variant_name, seed, output_dir):
    environment = config["environment"]
    log_path = Path(output_dir) / "logs" / f"seed_{int(seed)}" / f"{variant_name}.txt"
    environment["SaveTrainingData"] = str(log_path.resolve())
    if environment.get("SaveActionLog", False):
        environment["SaveActionLog"] = True
    return log_path.resolve()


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


def parse_metric_blocks(log_path):
    if not log_path.exists():
        return []

    current_block = None
    blocks = []
    with log_path.open("r", encoding="utf-8") as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line:
                continue
            step_match = STEP_PATTERN.match(line)
            if step_match:
                if current_block is not None:
                    blocks.append(current_block)
                current_block = {
                    "step": int(step_match.group(1)),
                    "metrics": {},
                }
                continue
            if current_block is None or ":" not in line:
                continue
            label, raw_value = line.split(":", 1)
            try:
                current_block["metrics"][label.strip()] = parse_metric_value(raw_value)
            except ValueError:
                continue
    if current_block is not None:
        blocks.append(current_block)
    return blocks


def mean(values):
    values = [value for value in values if value is not None]
    if not values:
        return None
    return sum(values) / len(values)


def sample_std(values):
    values = [value for value in values if value is not None]
    if len(values) < 2:
        return 0.0 if values else None
    avg = mean(values)
    return math.sqrt(sum((value - avg) ** 2 for value in values) / (len(values) - 1))


def summarize_log_window(log_path, window_steps):
    blocks = parse_metric_blocks(log_path)
    if not blocks:
        return {}, {
            "window_start_step": None,
            "window_end_step": None,
            "window_block_count": 0,
        }

    final_step = max(int(block["step"]) for block in blocks)
    threshold = final_step - int(window_steps)
    selected_blocks = [block for block in blocks if int(block["step"]) > threshold]
    if not selected_blocks:
        selected_blocks = [blocks[-1]]

    metric_names = []
    for block in selected_blocks:
        for metric_name in block["metrics"].keys():
            if metric_name not in metric_names:
                metric_names.append(metric_name)

    metrics = {}
    for metric_name in metric_names:
        values = [
            block["metrics"].get(metric_name)
            for block in selected_blocks
            if block["metrics"].get(metric_name) is not None
        ]
        metric_mean = mean(values)
        if metric_mean is not None:
            metrics[metric_name] = metric_mean

    metadata = {
        "window_start_step": min(int(block["step"]) for block in selected_blocks),
        "window_end_step": final_step,
        "window_block_count": len(selected_blocks),
    }
    return metrics, metadata


def build_variants(attack_types, levels):
    variants = []
    for attack_type in attack_types:
        if attack_type == "clean":
            variants.append(("clean", 0))
            continue
        for level in levels:
            variants.append((attack_type, int(level)))
    return variants


def resolve_seeds(args, base_config):
    if args.seeds:
        return [int(seed) for seed in args.seeds]
    if args.seed_count <= 0:
        raise ValueError("--seed-count must be a positive integer.")
    base_seed = int(base_config.get("general", {}).get("random_seed", 42))
    return [base_seed + offset for offset in range(args.seed_count)]


def compute_delta(clean_value, attack_value):
    if clean_value is None or attack_value is None:
        return None, None
    delta = attack_value - clean_value
    ratio = None if clean_value == 0 else delta / abs(clean_value)
    return delta, ratio


def format_csv_path(path):
    resolved_path = Path(path).resolve()
    project_root = Path(__file__).resolve().parent
    try:
        return str(resolved_path.relative_to(project_root))
    except ValueError:
        return str(resolved_path)


def numeric_metric_names(rows, metadata_keys):
    metric_names = []
    for row in rows:
        for key, value in row.items():
            if key in metadata_keys or key.endswith("_std") or key.endswith("_run_count"):
                continue
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if key not in metric_names:
                    metric_names.append(key)
    return metric_names


def add_seed_level_deltas(seed_rows, comparison_metrics):
    clean_by_seed = {
        row["seed"]: row
        for row in seed_rows
        if row.get("attack_type") == "clean"
    }
    for row in seed_rows:
        if row.get("attack_type") == "clean":
            continue
        clean_row = clean_by_seed.get(row["seed"])
        if clean_row is None:
            continue
        for metric_name in comparison_metrics:
            delta, ratio = compute_delta(clean_row.get(metric_name), row.get(metric_name))
            row[f"{metric_name}_delta"] = delta
            row[f"{metric_name}_degradation_ratio"] = ratio


def aggregate_seed_rows(seed_rows, variants, window_steps):
    metadata_keys = {
        "variant",
        "attack_type",
        "level",
        "seed",
        "log_path",
        "window_start_step",
        "window_end_step",
        "window_block_count",
    }
    metric_names = numeric_metric_names(seed_rows, metadata_keys)

    grouped_rows = {}
    for row in seed_rows:
        grouped_rows.setdefault(row["variant"], []).append(row)

    aggregate_rows = []
    for variant, rows in grouped_rows.items():
        first_row = rows[0]
        aggregate_row = {
            "variant": variant,
            "attack_type": first_row["attack_type"],
            "level": first_row["level"],
            "seed_count": len(rows),
            "seeds": " ".join(str(seed) for seed in sorted(row["seed"] for row in rows)),
            "summary_window_steps": int(window_steps),
            "window_start_step_mean": mean([row.get("window_start_step") for row in rows]),
            "window_end_step_mean": mean([row.get("window_end_step") for row in rows]),
            "window_block_count_mean": mean([row.get("window_block_count") for row in rows]),
            "log_paths": " | ".join(row["log_path"] for row in rows),
        }

        for metric_name in metric_names:
            values = [row.get(metric_name) for row in rows if row.get(metric_name) is not None]
            metric_mean = mean(values)
            if metric_mean is None:
                continue
            aggregate_row[metric_name] = metric_mean
            aggregate_row[f"{metric_name}_std"] = sample_std(values)
            aggregate_row[f"{metric_name}_run_count"] = len(values)

        aggregate_rows.append(aggregate_row)

    order = {
        build_variant_name(attack_type, level): index
        for index, (attack_type, level) in enumerate(variants)
    }
    aggregate_rows.sort(key=lambda row: order.get(row["variant"], 10_000))
    return aggregate_rows


def write_csv(path, rows):
    all_columns = []
    for row in rows:
        for key in row.keys():
            if key not in all_columns:
                all_columns.append(key)

    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=all_columns)
        writer.writeheader()
        writer.writerows(rows)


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
    seeds = resolve_seeds(args, base_config)
    seed_rows = []
    comparison_metrics = (
        "PacketLossRate",
        "NetworkThroughput",
        "AverageE2eDelay",
        "AverageHopCount",
        "CumulativeReward",
        "AverageEndingReward",
        "StateAttackDecisionBiasRate",
    )

    print(f"[plan] variants={len(variants)}, seeds={seeds}, summary_window_steps={args.summary_window_steps}")

    for seed in seeds:
        seed_config_dir = config_dir / f"seed_{int(seed)}"
        seed_config_dir.mkdir(parents=True, exist_ok=True)

        for attack_type, level in variants:
            variant_name = build_variant_name(attack_type, level)
            run_name = f"{variant_name}_seed_{int(seed)}"
            variant_config = copy.deepcopy(base_config)
            variant_config["general"]["random_seed"] = int(seed)
            if args.disable_visualize:
                variant_config["environment"]["visualize"] = False
            override_attack_config(variant_config, attack_type, level)
            log_path = override_output_paths(variant_config, variant_name, seed, output_dir)
            isolate_training_paths(variant_config, str(output_dir), run_name)
            if not args.rewrite_training_paths:
                agent_config = variant_config.get("agent", {})
                sharing_mode = str(agent_config.get("agent_sharing_mode", "shared")).strip().lower()
                if sharing_mode != "independent":
                    for key in ("model_path", "bootstrap_model_path", "independent_model_dir"):
                        if key in base_agent_config:
                            agent_config[key] = base_agent_config[key]

            if log_path.exists():
                log_path.unlink()

            config_path = seed_config_dir / f"{variant_name}.yaml"
            dump_yaml(config_path, variant_config)

            print(f"[run] seed={seed} variant={variant_name}")
            subprocess.run(
                [sys.executable, str(Path(__file__).with_name("PRC.py")), "--config", str(config_path)],
                check=True,
            )

            window_metrics, window_metadata = summarize_log_window(log_path, args.summary_window_steps)
            row = {
                "variant": variant_name,
                "attack_type": attack_type,
                "level": level,
                "seed": int(seed),
                "log_path": format_csv_path(log_path),
            }
            row.update(window_metadata)
            row.update(window_metrics)
            seed_rows.append(row)

    add_seed_level_deltas(seed_rows, comparison_metrics)
    summary_rows = aggregate_seed_rows(seed_rows, variants, args.summary_window_steps)

    by_seed_summary_path = output_dir / "summary_by_seed.csv"
    write_csv(by_seed_summary_path, seed_rows)

    summary_path = output_dir / "summary.csv"
    write_csv(summary_path, summary_rows)

    print(f"[done] per-seed summary saved to {by_seed_summary_path}")
    print(f"[done] aggregate summary saved to {summary_path}")


if __name__ == "__main__":
    main()
