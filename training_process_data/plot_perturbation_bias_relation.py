from __future__ import annotations

import argparse
import csv
import html
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


DISPLAY_NAMES = {
    "fgsm_level_1": "FGSM",
    "pgd_level_1": "PGD",
    "gaussian_level_1": "Gaussian",
    "dropout_level_1": "Dropout",
    "mixed_level_1": "Mixed",
}


POINT_COLORS = {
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
        description="Draw the relationship between perturbation norm and decision bias rate."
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
        default=script_dir / "perturbation_bias_relation.svg",
        help="Output SVG or HTML path.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Perturbation Norm and Decision Bias Rate",
        help="Figure title.",
    )
    parser.add_argument(
        "--norm",
        choices=("l2", "linf"),
        default="l2",
        help="Perturbation norm used as the x-axis.",
    )
    return parser.parse_args()


def escape_svg(value: object) -> str:
    return html.escape(str(value), quote=True)


def format_number(value: float) -> str:
    if abs(value) >= 100:
        return f"{value:.1f}"
    if abs(value) >= 10:
        return f"{value:.1f}"
    if abs(value) >= 1:
        return f"{value:.2f}"
    return f"{value:.3f}"


def parse_float(raw_value: str) -> float:
    value = raw_value.strip()
    if not value:
        return 0.0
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


def build_points(rows: Sequence[Dict[str, str]], norm: str) -> List[Dict[str, float | str]]:
    norm_key = "StateAttackAvgPerturbationL2" if norm == "l2" else "StateAttackAvgPerturbationLInf"
    points: List[Dict[str, float | str]] = []
    for row in order_attack_rows(rows):
        name = variant_display_name(row["variant"])
        points.append(
            {
                "name": name,
                "x": parse_float(row.get(norm_key, "")),
                "y": parse_float(row.get("StateAttackDecisionBiasRate", "")) * 100.0,
                "target_hit": parse_float(row.get("StateAttackTargetHitRate", "")) * 100.0,
                "policy_drop": parse_float(row.get("StateAttackAvgPolicyValueDrop", "")),
            }
        )
    if not points:
        raise ValueError("No attack rows found in summary CSV.")
    return points


def padded_range(values: Sequence[float], lower_bound: float | None = None) -> Tuple[float, float]:
    min_value = min(values)
    max_value = max(values)
    if lower_bound is not None:
        min_value = min(min_value, lower_bound)
    if min_value == max_value:
        padding = abs(min_value) * 0.1 if min_value else 1.0
        min_value -= padding
        max_value += padding
    else:
        padding = (max_value - min_value) * 0.12
        min_value -= padding
        max_value += padding
    if lower_bound is not None:
        min_value = max(lower_bound, min_value)
    return min_value, max_value


def tick_values(min_value: float, max_value: float, count: int = 5) -> List[float]:
    return [min_value + (max_value - min_value) * idx / count for idx in range(count + 1)]


def build_svg_document(points: Sequence[Dict[str, float | str]], title: str, norm: str) -> str:
    width = 1180
    height = 760
    margin_left = 96
    margin_right = 56
    margin_top = 96
    margin_bottom = 92
    plot_left = margin_left
    plot_right = width - margin_right
    plot_top = margin_top
    plot_bottom = height - margin_bottom
    plot_width = plot_right - plot_left
    plot_height = plot_bottom - plot_top

    x_values = [float(point["x"]) for point in points]
    y_values = [float(point["y"]) for point in points]
    x_min, x_max = padded_range(x_values, lower_bound=0.0)
    y_min, y_max = padded_range(y_values, lower_bound=0.0)

    def scale_x(value: float) -> float:
        return plot_left + (value - x_min) / (x_max - x_min) * plot_width

    def scale_y(value: float) -> float:
        return plot_top + (y_max - value) / (y_max - y_min) * plot_height

    x_label = "Average Perturbation L2 Norm" if norm == "l2" else "Average Perturbation LInf Norm"
    note = "Each point represents one attack group; bubble size reflects target hit rate."

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{escape_svg(title)}">',
        """  <style>
    .figure-bg {
      fill: #f8fafc;
    }
    .figure-title {
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 24px;
      font-weight: 700;
      fill: #0f172a;
    }
    .figure-note {
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 13px;
      fill: #475569;
    }
    .axis-label {
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 13px;
      font-weight: 700;
      fill: #334155;
    }
    .tick-label {
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 11px;
      fill: #475569;
    }
    .point-label {
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 13px;
      font-weight: 700;
      fill: #111827;
    }
    .value-label {
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 11px;
      fill: #475569;
    }
    .legend-label {
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 13px;
      fill: #1f2937;
    }
    .grid-line {
      stroke: #e2e8f0;
      stroke-width: 1;
    }
    .grid-line.light {
      stroke: #f1f5f9;
    }
    .axis-line {
      stroke: #111827;
      stroke-width: 1.4;
    }
  </style>""",
        f'  <rect x="0" y="0" width="{width}" height="{height}" class="figure-bg" />',
        f'  <text x="{width / 2:.1f}" y="34" text-anchor="middle" class="figure-title">{escape_svg(title)}</text>',
        f'  <text x="{width / 2:.1f}" y="58" text-anchor="middle" class="figure-note">{escape_svg(note)}</text>',
        f'  <rect x="{plot_left}" y="{plot_top}" width="{plot_width}" height="{plot_height}" rx="12" fill="#ffffff" stroke="#dbe2ea" stroke-width="1.2" />',
    ]

    for tick in tick_values(y_min, y_max):
        tick_y = scale_y(tick)
        parts.append(
            f'  <line x1="{plot_left}" y1="{tick_y:.2f}" x2="{plot_right}" y2="{tick_y:.2f}" class="grid-line" />'
        )
        parts.append(
            f'  <text x="{plot_left - 12}" y="{tick_y + 4:.2f}" text-anchor="end" class="tick-label">{escape_svg(format_number(tick))}</text>'
        )

    for tick in tick_values(x_min, x_max):
        tick_x = scale_x(tick)
        parts.append(
            f'  <line x1="{tick_x:.2f}" y1="{plot_top}" x2="{tick_x:.2f}" y2="{plot_bottom}" class="grid-line light" />'
        )
        parts.append(
            f'  <text x="{tick_x:.2f}" y="{plot_bottom + 25}" text-anchor="middle" class="tick-label">{escape_svg(format_number(tick))}</text>'
        )

    parts.extend(
        [
            f'  <line x1="{plot_left}" y1="{plot_bottom}" x2="{plot_right}" y2="{plot_bottom}" class="axis-line" />',
            f'  <line x1="{plot_left}" y1="{plot_top}" x2="{plot_left}" y2="{plot_bottom}" class="axis-line" />',
            f'  <text x="{width / 2:.1f}" y="{height - 28}" text-anchor="middle" class="axis-label">{escape_svg(x_label)}</text>',
            (
                f'  <text x="28" y="{height / 2:.1f}" text-anchor="middle" class="axis-label" '
                f'transform="rotate(-90 28 {height / 2:.1f})">Decision Bias Rate (%)</text>'
            ),
        ]
    )

    for point in points:
        name = str(point["name"])
        x = float(point["x"])
        y = float(point["y"])
        target_hit = float(point["target_hit"])
        policy_drop = float(point["policy_drop"])
        cx = scale_x(x)
        cy = scale_y(y)
        radius = 8.0 + target_hit / 100.0 * 16.0
        color = POINT_COLORS.get(name, "#334155")
        label_dx = 14 if name != "Dropout" else -16
        anchor = "start" if label_dx > 0 else "end"
        parts.extend(
            [
                f'  <circle cx="{cx:.2f}" cy="{cy:.2f}" r="{radius:.2f}" fill="{color}" fill-opacity="0.82" stroke="#ffffff" stroke-width="2.4" />',
                f'  <text x="{cx + label_dx:.2f}" y="{cy - 8:.2f}" text-anchor="{anchor}" class="point-label">{escape_svg(name)}</text>',
                (
                    f'  <text x="{cx + label_dx:.2f}" y="{cy + 8:.2f}" text-anchor="{anchor}" class="value-label">'
                    f'x={escape_svg(format_number(x))}, y={escape_svg(format_number(y))}%, drop={escape_svg(format_number(policy_drop))}</text>'
                ),
            ]
        )

    legend_x = plot_left
    legend_y = 76
    cursor_x = legend_x
    for point in points:
        name = str(point["name"])
        color = POINT_COLORS.get(name, "#334155")
        parts.extend(
            [
                f'  <circle cx="{cursor_x + 7}" cy="{legend_y - 4}" r="7" fill="{color}" fill-opacity="0.82" />',
                f'  <text x="{cursor_x + 20}" y="{legend_y}" class="legend-label">{escape_svg(name)}</text>',
            ]
        )
        cursor_x += 26 + len(name) * 9 + 28

    parts.append("</svg>")
    return "\n".join(parts)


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
      max-width: 1260px;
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
    points = build_points(rows, args.norm)
    svg_content = build_svg_document(points, args.title, args.norm)
    output_path = args.output.resolve()
    write_output(output_path, svg_content, args.title)
    print(f"Saved figure to: {output_path}")


if __name__ == "__main__":
    main()
