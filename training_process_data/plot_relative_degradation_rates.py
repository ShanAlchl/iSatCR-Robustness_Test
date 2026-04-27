from __future__ import annotations

import argparse
import csv
import html
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


@dataclass(frozen=True)
class MetricSpec:
    key: str
    title: str
    ylabel: str
    higher_is_worse: bool


METRICS: Tuple[MetricSpec, ...] = (
    MetricSpec("PacketLossRate", "Packet Loss Rate", "Degradation (%)", True),
    MetricSpec("NetworkThroughput", "Network Throughput", "Degradation (%)", False),
    MetricSpec("AverageE2eDelay", "Average E2E Delay", "Degradation (%)", True),
    MetricSpec("AverageHopCount", "Average Hop Count", "Degradation (%)", True),
    MetricSpec("CumulativeReward", "Cumulative Reward", "Degradation (%)", False),
    MetricSpec("AverageEndingReward", "Average Ending Reward", "Degradation (%)", False),
)


DISPLAY_NAMES = {
    "fgsm_level_1": "FGSM",
    "pgd_level_1": "PGD",
    "gaussian_level_1": "Gaussian",
    "dropout_level_1": "Dropout",
    "mixed_level_1": "Mixed",
}


BAR_COLORS = {
    "FGSM": "#dc2626",
    "PGD": "#059669",
    "Gaussian": "#d97706",
    "Dropout": "#7c3aed",
    "Mixed": "#0891b2",
}


DEFAULT_VARIANT_ORDER = (
    "fgsm_level_1",
    "pgd_level_1",
    "gaussian_level_1",
    "dropout_level_1",
    "mixed_level_1",
)


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    parser = argparse.ArgumentParser(
        description="Draw relative performance degradation rates of attack groups against clean baseline."
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=project_root / "robustness_runs" / "summary.csv",
        help="Path to robustness summary CSV.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=script_dir / "relative_degradation_rates.svg",
        help="Output SVG or HTML path.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Relative Performance Degradation Compared with Clean Baseline",
        help="Figure title.",
    )
    return parser.parse_args()


def escape_svg(value: object) -> str:
    return html.escape(str(value), quote=True)


def format_number(value: float) -> str:
    if abs(value) >= 1000:
        return f"{value:.0f}"
    if abs(value) >= 100:
        return f"{value:.1f}"
    if abs(value) >= 10:
        return f"{value:.1f}"
    return f"{value:.2f}"


def parse_float(raw_value: str) -> float:
    value = raw_value.strip()
    if not value:
        raise ValueError("Empty numeric value in summary CSV.")
    return float(value)


def load_summary_rows(summary_path: Path) -> List[Dict[str, str]]:
    if not summary_path.exists():
        raise FileNotFoundError(f"Summary CSV not found: {summary_path}")
    with summary_path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def variant_display_name(variant: str) -> str:
    return DISPLAY_NAMES.get(variant, variant.replace("_", " ").title())


def order_attack_rows(rows: Iterable[Dict[str, str]]) -> List[Dict[str, str]]:
    rows_by_variant = {row["variant"]: row for row in rows}
    ordered = [rows_by_variant[name] for name in DEFAULT_VARIANT_ORDER if name in rows_by_variant]
    remaining = [
        row
        for row in rows
        if row["variant"] not in DEFAULT_VARIANT_ORDER and row.get("attack_type", "").lower() != "clean"
    ]
    return ordered + remaining


def compute_degradation_rate(clean_value: float, attack_value: float, metric: MetricSpec) -> float:
    if clean_value == 0:
        if attack_value == 0:
            return 0.0
        raise ZeroDivisionError(f"Clean baseline for {metric.key} is zero; relative rate is undefined.")

    if metric.higher_is_worse:
        return (attack_value - clean_value) / abs(clean_value) * 100.0
    return (clean_value - attack_value) / abs(clean_value) * 100.0


def build_degradation_table(rows: Sequence[Dict[str, str]]) -> Dict[str, Dict[str, float]]:
    clean_row = next(
        (row for row in rows if row.get("attack_type", "").lower() == "clean" or row.get("variant") == "clean"),
        None,
    )
    if clean_row is None:
        raise ValueError("No clean baseline row found in summary CSV.")

    attack_rows = order_attack_rows(rows)
    table: Dict[str, Dict[str, float]] = {}
    for row in attack_rows:
        run_name = variant_display_name(row["variant"])
        table[run_name] = {}
        for metric in METRICS:
            clean_value = parse_float(clean_row[metric.key])
            attack_value = parse_float(row[metric.key])
            table[run_name][metric.key] = compute_degradation_rate(clean_value, attack_value, metric)
    return table


def compute_axis_range(values: Sequence[float]) -> Tuple[float, float]:
    y_min = min(min(values), 0.0)
    y_max = max(max(values), 0.0)
    if y_min == y_max:
        y_min -= 1.0
        y_max += 1.0
    padding = (y_max - y_min) * 0.12
    return y_min - padding, y_max + padding


def tick_values(y_min: float, y_max: float, count: int = 5) -> List[float]:
    return [y_min + (y_max - y_min) * idx / count for idx in range(count + 1)]


def render_panel(
    metric: MetricSpec,
    degradation_table: Dict[str, Dict[str, float]],
    x: int,
    y: int,
    width: int,
    height: int,
) -> str:
    run_names = list(degradation_table.keys())
    values = [degradation_table[name][metric.key] for name in run_names]
    y_min, y_max = compute_axis_range(values)

    plot_left = x + 70
    plot_right = x + width - 24
    plot_top = y + 42
    plot_bottom = y + height - 68
    plot_width = plot_right - plot_left
    plot_height = plot_bottom - plot_top

    def scale_y(value: float) -> float:
        return plot_top + (y_max - value) / (y_max - y_min) * plot_height

    zero_y = scale_y(0.0)
    bar_gap = 16
    bar_width = max(28, (plot_width - bar_gap * (len(run_names) + 1)) / max(1, len(run_names)))

    parts = [
        f'<g>',
        f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="12" fill="#ffffff" stroke="#dbe2ea" stroke-width="1.2" />',
        f'<text x="{x + width / 2:.1f}" y="{y + 25}" text-anchor="middle" class="panel-title">{escape_svg(metric.title)}</text>',
    ]

    for tick in tick_values(y_min, y_max):
        tick_y = scale_y(tick)
        parts.append(
            f'<line x1="{plot_left}" y1="{tick_y:.2f}" x2="{plot_right}" y2="{tick_y:.2f}" class="grid-line" />'
        )
        parts.append(
            f'<text x="{plot_left - 8}" y="{tick_y + 4:.2f}" text-anchor="end" class="tick-label">{escape_svg(format_number(tick))}</text>'
        )

    parts.extend(
        [
            f'<line x1="{plot_left}" y1="{plot_bottom}" x2="{plot_right}" y2="{plot_bottom}" class="axis-line" />',
            f'<line x1="{plot_left}" y1="{plot_top}" x2="{plot_left}" y2="{plot_bottom}" class="axis-line" />',
            f'<line x1="{plot_left}" y1="{zero_y:.2f}" x2="{plot_right}" y2="{zero_y:.2f}" class="zero-line" />',
            (
                f'<text x="{x + 18}" y="{y + height / 2:.1f}" text-anchor="middle" class="axis-label" '
                f'transform="rotate(-90 {x + 18} {y + height / 2:.1f})">{escape_svg(metric.ylabel)}</text>'
            ),
        ]
    )

    cursor_x = plot_left + bar_gap
    for name, value in zip(run_names, values):
        bar_top = scale_y(max(value, 0.0))
        bar_bottom = scale_y(min(value, 0.0))
        bar_height = max(1.0, abs(bar_bottom - bar_top))
        color = BAR_COLORS.get(name, "#334155")
        parts.append(
            f'<rect x="{cursor_x:.2f}" y="{bar_top:.2f}" width="{bar_width:.2f}" height="{bar_height:.2f}" '
            f'rx="4" fill="{color}" />'
        )
        label_y = bar_top - 7 if value >= 0 else bar_bottom + 15
        parts.append(
            f'<text x="{cursor_x + bar_width / 2:.2f}" y="{label_y:.2f}" text-anchor="middle" class="value-label">{escape_svg(format_number(value))}</text>'
        )
        parts.append(
            f'<text x="{cursor_x + bar_width / 2:.2f}" y="{plot_bottom + 24}" text-anchor="middle" class="tick-label">{escape_svg(name)}</text>'
        )
        cursor_x += bar_width + bar_gap

    parts.append("</g>")
    return "\n".join(parts)


def build_svg_document(degradation_table: Dict[str, Dict[str, float]], title: str) -> str:
    width = 1500
    height = 960
    margin_x = 34
    margin_y = 82
    panel_gap_x = 28
    panel_gap_y = 28
    panel_width = (width - 2 * margin_x - 2 * panel_gap_x) // 3
    panel_height = (height - margin_y - 44 - panel_gap_y) // 2

    panels = []
    for idx, metric in enumerate(METRICS):
        row = idx // 3
        col = idx % 3
        panel_x = margin_x + col * (panel_width + panel_gap_x)
        panel_y = margin_y + row * (panel_height + panel_gap_y)
        panels.append(render_panel(metric, degradation_table, panel_x, panel_y, panel_width, panel_height))

    legend_parts = []
    cursor_x = margin_x
    legend_y = 54
    for name in degradation_table.keys():
        color = BAR_COLORS.get(name, "#334155")
        legend_parts.extend(
            [
                f'<rect x="{cursor_x}" y="{legend_y - 10}" width="18" height="12" rx="3" fill="{color}" />',
                f'<text x="{cursor_x + 26}" y="{legend_y}" class="legend-label">{escape_svg(name)}</text>',
            ]
        )
        cursor_x += 28 + len(name) * 9 + 30

    note = "Positive values indicate degradation; negative values indicate improvement relative to Clean."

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
    .figure-note {{
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 13px;
      fill: #475569;
    }}
    .panel-title {{
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 16px;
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
    .value-label {{
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 11px;
      font-weight: 700;
      fill: #111827;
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
    .axis-line {{
      stroke: #111827;
      stroke-width: 1.3;
    }}
    .zero-line {{
      stroke: #0f172a;
      stroke-width: 1.5;
      stroke-dasharray: 5 4;
    }}
  </style>
  <rect x="0" y="0" width="{width}" height="{height}" class="figure-bg" />
  <text x="{width / 2:.1f}" y="30" text-anchor="middle" class="figure-title">{escape_svg(title)}</text>
  {"".join(legend_parts)}
  <text x="{width - margin_x}" y="58" text-anchor="end" class="figure-note">{escape_svg(note)}</text>
  {"".join(panels)}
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
      max-width: 1580px;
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
    if output_path.suffix.lower() == ".html":
        output_path.write_text(build_html_document(svg_content, title), encoding="utf-8")
    else:
        output_path.write_text(svg_content, encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows = load_summary_rows(args.summary.resolve())
    degradation_table = build_degradation_table(rows)
    svg_content = build_svg_document(degradation_table, args.title)
    output_path = args.output.resolve()
    write_output(output_path, svg_content, args.title)
    print(f"Saved figure to: {output_path}")


if __name__ == "__main__":
    main()
