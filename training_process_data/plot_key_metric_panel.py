from __future__ import annotations

import argparse
import html
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


STEP_PATTERN = re.compile(r"^====== step (\d+) ======$")


@dataclass(frozen=True)
class MetricSpec:
    key: str
    title: str
    ylabel: str
    labels: Tuple[str, ...]
    scale: float = 1.0
    min_value: Optional[float] = None
    max_value: Optional[float] = None


METRICS: List[MetricSpec] = [
    MetricSpec(
        key="packet_loss_rate",
        title="PacketLossRate",
        ylabel="Packet Loss Rate (%)",
        labels=("PacketLossRate",),
        scale=100.0,
        min_value=0.0,
    ),
    MetricSpec(
        key="average_ending_reward",
        title="AverageEndingReward",
        ylabel="Average Ending Reward",
        labels=("AverageEndingReward", "Average ending reward"),
    ),
    MetricSpec(
        key="avg_packet_node_visits",
        title="AvgPacketNodeVisits",
        ylabel="Average Packet Node Visits",
        labels=("AvgPacketNodeVisits",),
        min_value=0.0,
    ),
    MetricSpec(
        key="average_e2e_delay",
        title="AverageE2eDelay",
        ylabel="Average E2E Delay (seconds)",
        labels=(
            "AverageE2eDelay",
            "AverageE2eDelay(Average delay for successful transmissions)",
        ),
        min_value=0.0,
    ),
]

DEFAULT_LOG_ORDER = [
    "clean.txt",
    "fgsm_level_1.txt",
    "pgd_level_1.txt",
    "gaussian_level_1.txt",
    "dropout_level_1.txt",
    "mixed_level_1.txt",
]

DISPLAY_NAMES = {
    "clean": "Clean",
    "fgsm_level_1": "FGSM",
    "pgd_level_1": "PGD",
    "gaussian_level_1": "Gaussian",
    "dropout_level_1": "Dropout",
    "mixed_level_1": "Mixed",
}

SERIES_COLORS = [
    "#1d4ed8",
    "#dc2626",
    "#059669",
    "#d97706",
    "#7c3aed",
    "#0891b2",
    "#be123c",
    "#65a30d",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Draw a 2x2 paper-friendly key-metric panel from training logs without third-party plotting libs."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory containing training metric logs.",
    )
    parser.add_argument(
        "--files",
        nargs="+",
        default=None,
        help="Optional explicit log filenames or paths.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "key_metric_panel.svg",
        help="Output SVG or HTML path. Defaults to key_metric_panel.svg.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Key Performance Trends Under State-Observation Attacks",
        help="Figure title.",
    )
    return parser.parse_args()


def normalize_run_name(log_path: Path) -> str:
    stem = log_path.stem
    return DISPLAY_NAMES.get(stem, stem.replace("_", " ").title())


def resolve_log_files(input_dir: Path, provided_files: Optional[Iterable[str]]) -> List[Path]:
    if provided_files:
        resolved = []
        for raw_path in provided_files:
            candidate = Path(raw_path)
            if not candidate.is_absolute():
                candidate = input_dir / candidate
            if not candidate.exists():
                raise FileNotFoundError(f"Log file not found: {candidate}")
            resolved.append(candidate.resolve())
        return resolved

    resolved = []
    for filename in DEFAULT_LOG_ORDER:
        candidate = (input_dir / filename).resolve()
        if candidate.exists():
            resolved.append(candidate)

    if not resolved:
        raise FileNotFoundError(
            f"No default log files were found under {input_dir}. Pass --files to specify explicit log paths."
        )
    return resolved


def parse_metric_value(raw_value: str) -> Optional[float]:
    value = raw_value.strip()
    if value == "None":
        return None

    for suffix in (" Mbps", " ms", " seconds", " hops"):
        if value.endswith(suffix):
            value = value[: -len(suffix)].strip()
            break

    if value.endswith("%"):
        return float(value[:-1].strip()) / 100.0
    return float(value)


def parse_training_log(log_path: Path) -> List[Dict[str, object]]:
    blocks: List[Dict[str, object]] = []
    current_block: Optional[Dict[str, object]] = None

    def finalize_block() -> None:
        nonlocal current_block
        if current_block is not None:
            blocks.append(current_block)
            current_block = None

    with log_path.open("r", encoding="utf-8") as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line:
                continue

            step_match = STEP_PATTERN.match(line)
            if step_match:
                finalize_block()
                current_block = {
                    "step": int(step_match.group(1)),
                    "metrics": {},
                }
                continue

            if current_block is None or ":" not in line:
                continue

            label, raw_value = line.split(":", 1)
            current_block["metrics"][label.strip()] = raw_value.strip()

    finalize_block()
    return blocks


def build_metric_series(blocks: List[Dict[str, object]], metric_spec: MetricSpec) -> List[Tuple[int, float]]:
    points: List[Tuple[int, float]] = []
    for block in blocks:
        metrics = block["metrics"]
        raw_value = None
        for label in metric_spec.labels:
            if label in metrics:
                raw_value = metrics[label]
                break
        if raw_value is None:
            continue

        value = parse_metric_value(raw_value)
        if value is None:
            continue
        points.append((int(block["step"]), float(value) * metric_spec.scale))
    return points


def format_number(value: float) -> str:
    if abs(value) >= 1000 or (abs(value) > 0 and abs(value) < 0.01):
        return f"{value:.3e}"
    return f"{value:.3f}"


def compute_axis_ranges(
    metric_spec: MetricSpec,
    series_list: Sequence[Dict[str, object]],
) -> Tuple[float, float, float, float]:
    all_steps = [point[0] for series in series_list for point in series["points"]]
    all_values = [point[1] for series in series_list for point in series["points"]]
    if not all_steps or not all_values:
        raise ValueError(f"No data available for metric '{metric_spec.key}'.")

    x_min = float(min(all_steps))
    x_max = float(max(all_steps))
    y_min = float(min(all_values))
    y_max = float(max(all_values))

    if x_min == x_max:
        x_min -= 1.0
        x_max += 1.0

    if y_min == y_max:
        padding = abs(y_min) * 0.05 if y_min != 0 else 1.0
        y_min -= padding
        y_max += padding
    else:
        padding = (y_max - y_min) * 0.10
        y_min -= padding
        y_max += padding

    if metric_spec.min_value is not None:
        y_min = max(metric_spec.min_value, y_min)
    if metric_spec.max_value is not None:
        y_max = min(metric_spec.max_value, y_max)

    if y_min == y_max:
        y_min -= 1.0
        y_max += 1.0

    return x_min, x_max, y_min, y_max


def escape_svg(value: str) -> str:
    return html.escape(str(value), quote=True)


def render_panel_svg(
    metric_spec: MetricSpec,
    series_list: Sequence[Dict[str, object]],
    x: int,
    y: int,
    width: int,
    height: int,
) -> str:
    plot_left = x + 72
    plot_right = x + width - 24
    plot_top = y + 34
    plot_bottom = y + height - 54
    plot_width = plot_right - plot_left
    plot_height = plot_bottom - plot_top

    x_min, x_max, y_min, y_max = compute_axis_ranges(metric_spec, series_list)

    def scale_x(step: float) -> float:
        return plot_left + (step - x_min) / (x_max - x_min) * plot_width

    def scale_y(value: float) -> float:
        return plot_top + (y_max - value) / (y_max - y_min) * plot_height

    parts = [
        f'<g transform="translate(0,0)">',
        f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="14" fill="#ffffff" stroke="#dbe2ea" stroke-width="1.2" />',
        f'<text x="{x + width / 2:.1f}" y="{y + 22}" text-anchor="middle" class="panel-title">{escape_svg(metric_spec.title)}</text>',
    ]

    y_tick_count = 5
    for idx in range(y_tick_count + 1):
        tick_value = y_min + (y_max - y_min) * idx / y_tick_count
        tick_y = scale_y(tick_value)
        parts.append(
            f'<line x1="{plot_left}" y1="{tick_y:.2f}" x2="{plot_right}" y2="{tick_y:.2f}" class="grid-line" />'
        )
        parts.append(
            f'<text x="{plot_left - 8}" y="{tick_y + 4:.2f}" text-anchor="end" class="tick-label">{escape_svg(format_number(tick_value))}</text>'
        )

    x_tick_count = 5
    for idx in range(x_tick_count + 1):
        tick_step = x_min + (x_max - x_min) * idx / x_tick_count
        tick_x = scale_x(tick_step)
        parts.append(
            f'<line x1="{tick_x:.2f}" y1="{plot_top}" x2="{tick_x:.2f}" y2="{plot_bottom}" class="grid-line light" />'
        )
        parts.append(
            f'<text x="{tick_x:.2f}" y="{plot_bottom + 22}" text-anchor="middle" class="tick-label">{int(round(tick_step))}</text>'
        )

    parts.extend(
        [
            f'<line x1="{plot_left}" y1="{plot_bottom}" x2="{plot_right}" y2="{plot_bottom}" class="axis-line" />',
            f'<line x1="{plot_left}" y1="{plot_top}" x2="{plot_left}" y2="{plot_bottom}" class="axis-line" />',
            f'<text x="{x + width / 2:.1f}" y="{y + height - 18}" text-anchor="middle" class="axis-label">Training Step</text>',
            (
                f'<text x="{x + 18}" y="{y + height / 2:.1f}" text-anchor="middle" class="axis-label" '
                f'transform="rotate(-90 {x + 18} {y + height / 2:.1f})">{escape_svg(metric_spec.ylabel)}</text>'
            ),
        ]
    )

    for series in series_list:
        points = series["points"]
        if not points:
            continue
        polyline_points = " ".join(f"{scale_x(step):.2f},{scale_y(value):.2f}" for step, value in points)
        parts.append(
            f'<polyline fill="none" stroke="{series["color"]}" stroke-width="2.5" stroke-linejoin="round" '
            f'stroke-linecap="round" points="{polyline_points}" />'
        )

    parts.append("</g>")
    return "\n".join(parts)


def build_svg_document(
    run_series: Dict[str, Dict[str, List[Tuple[int, float]]]],
    title: str,
) -> str:
    width = 1400
    height = 980
    margin_x = 34
    margin_y = 90
    panel_gap_x = 28
    panel_gap_y = 28
    panel_width = (width - 2 * margin_x - panel_gap_x) // 2
    panel_height = (height - margin_y - 42 - panel_gap_y - 48) // 2

    metric_panels = []
    for idx, metric_spec in enumerate(METRICS):
        row = idx // 2
        col = idx % 2
        panel_x = margin_x + col * (panel_width + panel_gap_x)
        panel_y = margin_y + row * (panel_height + panel_gap_y)

        series_list = []
        for run_index, (run_name, metrics_by_key) in enumerate(run_series.items()):
            points = metrics_by_key.get(metric_spec.key, [])
            if not points:
                continue
            series_list.append(
                {
                    "name": run_name,
                    "color": SERIES_COLORS[run_index % len(SERIES_COLORS)],
                    "points": points,
                }
            )

        if not series_list:
            continue

        metric_panels.append(
            render_panel_svg(
                metric_spec=metric_spec,
                series_list=series_list,
                x=panel_x,
                y=panel_y,
                width=panel_width,
                height=panel_height,
            )
        )

    legend_parts = []
    legend_x = margin_x
    legend_y = 52
    cursor_x = legend_x
    for run_index, run_name in enumerate(run_series.keys()):
        color = SERIES_COLORS[run_index % len(SERIES_COLORS)]
        label = escape_svg(run_name)
        item_width = 24 + len(run_name) * 8 + 28
        if cursor_x + item_width > width - margin_x:
            legend_y += 24
            cursor_x = legend_x
        legend_parts.extend(
            [
                f'<line x1="{cursor_x}" y1="{legend_y}" x2="{cursor_x + 20}" y2="{legend_y}" stroke="{color}" stroke-width="3.2" stroke-linecap="round" />',
                f'<text x="{cursor_x + 28}" y="{legend_y + 4}" class="legend-label">{label}</text>',
            ]
        )
        cursor_x += item_width

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{escape_svg(title)}">
  <style>
    .figure-bg {{
      fill: #f8fafc;
    }}
    .figure-title {{
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 24px;
      font-weight: 700;
      fill: #0f172a;
    }}
    .panel-title {{
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 17px;
      font-weight: 700;
      fill: #111827;
    }}
    .axis-label {{
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 12px;
      font-weight: 600;
      fill: #334155;
    }}
    .tick-label {{
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 11px;
      fill: #475569;
    }}
    .legend-label {{
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 13px;
      fill: #1f2937;
    }}
    .grid-line {{
      stroke: #e2e8f0;
      stroke-width: 1;
    }}
    .grid-line.light {{
      stroke: #f1f5f9;
    }}
    .axis-line {{
      stroke: #111827;
      stroke-width: 1.4;
    }}
  </style>
  <rect x="0" y="0" width="{width}" height="{height}" class="figure-bg" />
  <text x="{width / 2:.1f}" y="30" text-anchor="middle" class="figure-title">{escape_svg(title)}</text>
  {"".join(legend_parts)}
  {"".join(metric_panels)}
</svg>
"""


def build_html_document(svg_content: str, title: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{escape_svg(title)}</title>
  <style>
    body {{
      margin: 0;
      background: #eef2f7;
      font-family: "Segoe UI", Arial, sans-serif;
    }}
    .page {{
      max-width: 1480px;
      margin: 0 auto;
      padding: 24px;
    }}
    .card {{
      background: #ffffff;
      border-radius: 18px;
      border: 1px solid #dbe2ea;
      box-shadow: 0 12px 40px rgba(15, 23, 42, 0.08);
      padding: 14px;
      overflow: auto;
    }}
    svg {{
      width: 100%;
      height: auto;
      display: block;
    }}
  </style>
</head>
<body>
  <main class="page">
    <div class="card">
      {svg_content}
    </div>
  </main>
</body>
</html>
"""


def write_output(output_path: Path, svg_content: str, title: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower()
    if suffix == ".html":
        output_path.write_text(build_html_document(svg_content, title), encoding="utf-8")
    else:
        output_path.write_text(svg_content, encoding="utf-8")


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    log_files = resolve_log_files(input_dir, args.files)

    run_series: Dict[str, Dict[str, List[Tuple[int, float]]]] = {}
    for log_path in log_files:
        blocks = parse_training_log(log_path)
        if not blocks:
            print(f"Skipped empty or unparsable log: {log_path}")
            continue

        run_name = normalize_run_name(log_path)
        run_series[run_name] = {}
        for metric_spec in METRICS:
            run_series[run_name][metric_spec.key] = build_metric_series(blocks, metric_spec)

    if not run_series:
        raise ValueError("No valid metric series were parsed from the selected log files.")

    svg_content = build_svg_document(run_series=run_series, title=args.title)
    output_path = args.output.resolve()
    write_output(output_path, svg_content, args.title)
    print(f"Saved figure to: {output_path}")


if __name__ == "__main__":
    main()
