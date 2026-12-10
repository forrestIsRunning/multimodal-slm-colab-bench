"""Draw the V2 report figures as standalone SVGs using the standard library."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from html import escape
from pathlib import Path
from typing import TypedDict


INK = "#162b3a"
MUTED = "#496170"
GRID = "#dce6ea"
AXIS = "#8299a5"
BLUE = "#086d9e"
TEAL = "#087e74"
ORANGE = "#b75221"
PURPLE = "#7657a6"
GPU_STYLES = {"L4": (BLUE, "circle"), "T4": (ORANGE, "diamond"), "A100": (PURPLE, "square")}
STAGE_COLORS = ("#607584", ORANGE, BLUE, TEAL)


class ParetoPoint(TypedDict):
    name: str
    gpu: str
    score: float
    throughput: float


class UpliftPair(TypedDict):
    name: str
    five_v1: float
    five_v2: float
    six_v1: float
    six_v2: float


class AblationSeries(TypedDict):
    name: str
    concurrency: Mapping[int, float]


def _open_svg(width: int, height: int, title: str, subtitle: str, description: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        'role="img" aria-labelledby="title description">',
        f'<title id="title">{escape(title)}</title>',
        f'<desc id="description">{escape(description)}</desc>',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<g font-family="DejaVu Sans, Arial, sans-serif">',
        _text(32, 43, title, size=27, weight=700),
        _text(32, 69, subtitle, size=14, color=MUTED),
    ]


def _save_svg(parts: list[str], path: Path) -> None:
    path.write_text("\n".join([*parts, "</g>", "</svg>", ""]), encoding="utf-8")


def _text(
    x: float,
    y: float,
    value: str,
    *,
    size: int = 14,
    color: str = INK,
    anchor: str = "start",
    weight: int = 400,
    halo: bool = False,
) -> str:
    outline = ' paint-order="stroke" stroke="#ffffff" stroke-width="3" stroke-linejoin="round"' if halo else ""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
        f'font-size="{size}" font-weight="{weight}" fill="{color}"{outline}>{escape(value)}</text>'
    )


def _line(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    color: str = GRID,
    width: float = 1,
    dash: str | None = None,
) -> str:
    dashed = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{color}" stroke-width="{width}"{dashed}/>'
    )


def _rect(x: float, y: float, width: float, height: float, color: str, *, radius: float = 0) -> str:
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{width:.1f}" height="{height:.1f}" '
        f'rx="{radius:.1f}" fill="{color}"/>'
    )


def _marker(x: float, y: float, color: str, shape: str, radius: float = 6) -> str:
    outline = f'fill="{color}" stroke="#ffffff" stroke-width="1.4"'
    if shape == "square":
        return (
            f'<rect x="{x - radius:.1f}" y="{y - radius:.1f}" '
            f'width="{2 * radius:.1f}" height="{2 * radius:.1f}" rx="1.2" {outline}/>'
        )
    if shape == "diamond":
        return (
            f'<path d="M {x:.1f} {y - radius - 1:.1f} L {x + radius + 1:.1f} {y:.1f} '
            f'L {x:.1f} {y + radius + 1:.1f} L {x - radius - 1:.1f} {y:.1f} Z" {outline}/>'
        )
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius}" {outline}/>'


def _tick_step(span: float, target_count: int = 6) -> float:
    magnitude = 10 ** math.floor(math.log10(span / target_count))
    scaled = span / target_count / magnitude
    return next(candidate * magnitude for candidate in (1, 2, 2.5, 5, 10) if candidate >= scaled)


def _axis_ticks(low: float, high: float, step: float) -> list[float]:
    return [number * step for number in range(math.floor(low / step), math.ceil(high / step) + 1)]


def _name(value: str) -> str:
    return value.partition(" (")[0]


def _gpu_label(name: str) -> str:
    upper_name = name.upper()
    return next((gpu for gpu in GPU_STYLES if gpu in upper_name), name)


def _label_position(
    x: float,
    y: float,
    label: str,
    occupied: list[tuple[float, float, float, float]],
    left: float,
    top: float,
    right: float,
    bottom: float,
) -> tuple[float, float, float]:
    """Keep point labels and marker boxes disjoint on the two-dimensional plot."""
    label_width = 5 + sum(3.8 if char in "ilI.-" else 8.5 for char in label)
    positions = (
        (x + 13, y - 17),
        (x - label_width - 13, y - 17),
        (x + 11, y + 3),
        (x - label_width - 11, y + 3),
        (x - label_width / 2, y - 23),
        (x - label_width / 2, y + 10),
    )
    for offset in (0, 17, -17, 34, -34, 51, -51):
        for candidate_x, candidate_y in positions:
            label_x = min(max(candidate_x, left), right - label_width)
            label_y = candidate_y + offset
            end = label_x + label_width
            base = label_y + 15
            if top <= label_y and base <= bottom and all(
                end <= x1 or x2 <= label_x or base <= y1 or y2 <= label_y for x1, y1, x2, y2 in occupied
            ):
                occupied.append((label_x, label_y, end, base))
                return label_x, label_y + 12, label_width
    return min(max(x + 11, left), right - label_width), min(max(y - 8, top + 12), bottom), label_width


def _pareto_svg(rows: Sequence[ParetoPoint], path: Path) -> None:
    width, height = 1056, 526
    left, top, right, bottom = 78, 145, 1016, 445
    max_throughput = max((row["throughput"] for row in rows), default=100)
    x_ticks = _axis_ticks(0, max(max_throughput * 1.06, 1), _tick_step(max(max_throughput, 1)))
    low_score = max(0, min((row["score"] for row in rows), default=0) - 5)
    high_score = min(100, max((row["score"] for row in rows), default=100) + 5)
    y_ticks = _axis_ticks(low_score, high_score, _tick_step(high_score - low_score))

    def x(value: float) -> float:
        return left + value / x_ticks[-1] * (right - left)

    def y(value: float) -> float:
        return bottom - (value - y_ticks[0]) / (y_ticks[-1] - y_ticks[0]) * (bottom - top)

    parts = _open_svg(
        width,
        height,
        "Capability versus serving throughput",
        "V2 benchmark runs at concurrency 32",
        "The scatter plot compares 5-Dim scores with aggregate output token throughput. "
        "The dashed line and outer rings identify nondominated configurations across all GPUs.",
    )
    gpu_names = list(dict.fromkeys([*GPU_STYLES, *sorted({_gpu_label(row["gpu"]) for row in rows})]))
    legend_x = left
    for gpu in gpu_names:
        if any(_gpu_label(row["gpu"]) == gpu for row in rows):
            color, shape = GPU_STYLES.get(gpu, (MUTED, "circle"))
            parts.extend([_marker(legend_x, 103, color, shape), _text(legend_x + 13, 108, gpu, size=13)])
            legend_x += 38 + len(gpu) * 9
    parts.extend(
        [
            _line(legend_x + 3, 103, legend_x + 34, 103, color=INK, width=1.8, dash="5 4"),
            _text(legend_x + 43, 108, "Pareto frontier", size=13),
        ]
    )
    for tick in x_ticks:
        parts.extend([_line(x(tick), top, x(tick), bottom), _text(x(tick), bottom + 23, f"{tick:g}", anchor="middle")])
    for tick in y_ticks:
        parts.extend([_line(left, y(tick), right, y(tick)), _text(left - 11, y(tick) + 5, f"{tick:g}", anchor="end")])
    parts.extend(
        [
            _line(left, top, left, bottom, color=AXIS),
            _line(left, bottom, right, bottom, color=AXIS),
            _text((left + right) / 2, height - 23, "Aggregate output throughput (tok/s)", weight=700, anchor="middle"),
            f'<g transform="translate(26 {(top + bottom) / 2:.1f}) rotate(-90)">',
            _text(0, 0, "5-Dim score (%)", weight=700, anchor="middle"),
            "</g>",
        ]
    )
    frontier = [
        row
        for row in rows
        if not any(
            other["throughput"] >= row["throughput"]
            and other["score"] >= row["score"]
            and (other["throughput"], other["score"]) != (row["throughput"], row["score"])
            for other in rows
        )
    ]
    frontier.sort(key=lambda row: row["throughput"])
    if frontier:
        first = frontier[0]
        step_path = f'M {x(first["throughput"]):.1f} {y(first["score"]):.1f}'
        for row in frontier[1:]:
            step_path += f' V {y(row["score"]):.1f} H {x(row["throughput"]):.1f}'
        parts.append(f'<path d="{step_path}" fill="none" stroke="{INK}" stroke-width="1.5" stroke-dasharray="5 4"/>')

    occupied = [
        (x(row["throughput"]) - 8, y(row["score"]) - 8, x(row["throughput"]) + 8, y(row["score"]) + 8)
        for row in rows
    ]
    points, leaders = [], []
    for row in sorted(rows, key=lambda row: (-row["score"], row["throughput"], row["name"])):
        point_x, point_y = x(row["throughput"]), y(row["score"])
        gpu = _gpu_label(row["gpu"])
        color, shape = GPU_STYLES.get(gpu, (MUTED, "circle"))
        name = _name(row["name"])
        label_x, label_y, label_width = _label_position(
            point_x, point_y, name, occupied, left + 3, top + 1, right, bottom - 2
        )
        label_right = label_x + label_width
        leader_x = min(max(point_x, label_x), label_right)
        leader_y = min(max(point_y, label_y - 9), label_y + 2)
        leaders.append(_line(point_x, point_y, leader_x, leader_y, color=AXIS))
        anchor = "end" if label_right < point_x else "start"
        text_x = label_right if anchor == "end" else label_x
        description = f'{name} · {gpu} · {row["score"]:.1f}% · {row["throughput"]:.2f} tok/s'
        points.append(f"<g><title>{escape(description)}</title>")
        if row in frontier:
            points.append(
                f'<circle cx="{point_x:.1f}" cy="{point_y:.1f}" r="10" fill="#ffffff" stroke="{INK}" stroke-width="1.2"/>'
            )
        points.extend(
            [
                _marker(point_x, point_y, color, shape),
                _text(text_x, label_y, name, size=12, anchor=anchor, halo=True),
                "</g>",
            ]
        )
    parts.extend(leaders)
    parts.extend(points)
    _save_svg(parts, path)


def _uplift_svg(rows: Sequence[UpliftPair], path: Path) -> None:
    width = 1056
    top, row_height = 119, 29
    bottom = top + len(rows) * row_height
    left_panels = (273, 670)
    panel_width = 334
    height = bottom + 66
    ordered = sorted(rows, key=lambda row: (round(row["five_v1"] - row["five_v2"], 2), row["name"]))
    changes = [
        [round(row["five_v2"] - row["five_v1"], 2) for row in ordered],
        [round(row["six_v2"] - row["six_v1"], 2) for row in ordered],
    ]
    values = [change for panel in changes for change in panel]
    low = min(*values, 0) if values else 0
    high = max(*values, 0.5) if values else 1
    step = _tick_step(high - low, 4)
    ticks = _axis_ticks(low, high, step)
    if ticks[-1] < high + step * 0.25:
        ticks.append(ticks[-1] + step)
    if low < 0 and ticks[0] > low - step * 0.25:
        ticks.insert(0, ticks[0] - step)
    parts = _open_svg(
        width,
        height,
        "Capability score changes from V1 to V2",
        "Matched models, ordered by their 5-Dim change",
        "Horizontal bars show V2 minus V1 in percentage points for 5-Dim and 6-Dim scores. "
        "Hover over a bar for the underlying scores.",
    )
    for i, row in enumerate(ordered):
        row_top = top + i * row_height
        if i % 2 == 0:
            parts.append(_rect(32, row_top, width - 64, row_height, "#f5f8f9"))
        parts.append(_text(40, row_top + 19, _name(row["name"]), size=13))
    panels = (
        ("5-Dim Vision + Video + GUI", "five_v1", "five_v2", BLUE),
        ("6-Dim Full Omni", "six_v1", "six_v2", TEAL),
    )
    for left, delta, (title, v1, v2, color) in zip(left_panels, changes, panels):
        def x(value: float) -> float:
            return left + (value - ticks[0]) / (ticks[-1] - ticks[0]) * panel_width

        parts.append(_text(left, top - 14, title, size=15, weight=700))
        for tick in ticks:
            parts.extend(
                [
                    _line(x(tick), top, x(tick), bottom, color=AXIS if tick == 0 else GRID),
                    _text(x(tick), bottom + 20, f"{tick:g}", size=12, anchor="middle"),
                ]
            )
        for i, (row, change) in enumerate(zip(ordered, delta)):
            cy = top + row_height * (i + 0.5)
            description = f'{_name(row["name"])} · {row[v1]:.2f}% in V1 · {row[v2]:.2f}% in V2'
            parts.append(f"<g><title>{escape(description)}</title>")
            start, end = sorted((x(0), x(change)))
            if change:
                parts.append(_rect(start, cy - 5, end - start, 10, color if change > 0 else ORANGE, radius=2))
            else:
                parts.append(_marker(start, cy, MUTED, "circle", radius=3.3))
            label = f"{change:+.2f}".rstrip("0").rstrip(".") if change else "0"
            label_x, anchor = (start - 7, "end") if change < 0 else (end + 7, "start")
            parts.extend([_text(label_x, cy + 4, label, size=12, anchor=anchor, weight=700), "</g>"])
    parts.append(_text(634, height - 17, "V2 minus V1 (percentage points)", weight=700, anchor="middle"))
    _save_svg(parts, path)


def _ablation_svg(rows: Sequence[AblationSeries], path: Path) -> None:
    width, height = 1056, 490
    left, top, right, bottom = 78, 155, 1016, 409
    concurrencies = sorted({concurrency for row in rows for concurrency in row["concurrency"]})
    high = max((value for row in rows for value in row["concurrency"].values()), default=100)
    step = _tick_step(max(high, 1), 5)
    ticks = _axis_ticks(0, max(high * 1.12, 1), step)

    def y(value: float) -> float:
        return bottom - value / ticks[-1] * (bottom - top)

    parts = _open_svg(
        width,
        height,
        "Throughput ablation",
        "Qwen3-VL-8B · FP8 weights · NVIDIA L4",
        "Bars compare aggregate output throughput across serving configurations and concurrency stages. "
        "The final stage is labeled with its measured values.",
    )
    for i, row in enumerate(rows):
        x = left + (i % 2) * 432
        text_y = 102 + (i // 2) * 24
        color = STAGE_COLORS[i % len(STAGE_COLORS)]
        parts.extend([_rect(x, text_y - 11, 15, 12, color, radius=2), _text(x + 23, text_y, row["name"], size=13)])
    for tick in ticks:
        parts.extend([_line(left, y(tick), right, y(tick)), _text(left - 11, y(tick) + 5, f"{tick:g}", anchor="end")])

    group_width = (right - left) / max(len(concurrencies), 1)
    bar_step = min(39, group_width * 0.87 / max(len(rows), 1))
    bar_width = bar_step * 0.83
    for i, concurrency in enumerate(concurrencies):
        center = left + (i + 0.5) * group_width
        parts.append(_text(center, bottom + 23, str(concurrency), anchor="middle"))
        for j, row in enumerate(rows):
            throughput = row["concurrency"].get(concurrency)
            if throughput is None:
                continue
            cx = center + bar_step * (j - (len(rows) - 1) / 2)
            bar_y = y(throughput)
            color = STAGE_COLORS[j % len(STAGE_COLORS)]
            description = f'{row["name"]} · c={concurrency} · {throughput:.2f} tok/s'
            parts.extend(
                [
                    f"<g><title>{escape(description)}</title>",
                    _rect(cx - bar_width / 2, bar_y, bar_width, bottom - bar_y, color, radius=2),
                    "</g>",
                ]
            )
            if concurrency == concurrencies[-1]:
                parts.append(_text(cx, bar_y - 7, f"{throughput:.1f}", size=11, anchor="middle", weight=700))
    parts.extend(
        [
            _line(left, top, left, bottom, color=AXIS),
            _line(left, bottom, right, bottom, color=AXIS),
            _text((left + right) / 2, height - 23, "Request concurrency", weight=700, anchor="middle"),
            '<g transform="translate(26 282) rotate(-90)">',
            _text(0, 0, "Aggregate output throughput (tok/s)", size=13, weight=700, anchor="middle"),
            "</g>",
        ]
    )
    _save_svg(parts, path)


def write_charts(
    assets_dir: Path,
    *,
    pareto: Sequence[ParetoPoint],
    uplift: Sequence[UpliftPair],
    ablation: Sequence[AblationSeries],
) -> None:
    """Write the three report figures from normalized V2 benchmark data."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    _pareto_svg(pareto, assets_dir / "v2_pareto_frontier.svg")
    _uplift_svg(uplift, assets_dir / "v2_v1_uplift.svg")
    _ablation_svg(ablation, assets_dir / "v2_throughput_ablation.svg")
