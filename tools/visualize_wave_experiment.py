#!/usr/bin/env python3
"""Render wave experiment results as standalone SVG files using the stdlib."""

import argparse
import html
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
COLORS = ("#2563eb", "#dc2626")


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def text(value):
    return html.escape(str(value), quote=True)


def label(item, index):
    parts = [f"{key}={item[key]}" for key in ("variant", "d_mode", "cross_lane_weight", "seed") if key in item]
    return ", ".join(parts) or f"run {index + 1}"


def svg(title, body, height=440):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{height}" viewBox="0 0 1000 {height}">\n'
            f'<rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" font-size="13" fill="#222">'
            f'<text x="70" y="25" font-size="17">{text(title)}</text>{body}</g></svg>\n')


def chart(title, series, xlabel, ylabel):
    points = [p for _, groups in series for group in groups for p in group]
    if not points:
        return None
    xmin, xmax = min(p[0] for p in points), max(p[0] for p in points)
    ymin, ymax = min(0, min(p[1] for p in points)), max(0, max(p[1] for p in points))
    if xmin == xmax:
        xmin, xmax = xmin - 0.5, xmax + 0.5
    if ymin == ymax:
        ymin, ymax = ymin - 0.5, ymax + 0.5
    def xy(x, y):
        return 75 + 820 * ((x - xmin) / (xmax - xmin)), 350 - 290 * ((y - ymin) / (ymax - ymin))
    body = '<path d="M75 60 V350 H895" fill="none" stroke="#555"/>'
    for i in range(5):
        y = ymin + (ymax - ymin) * i / 4
        py = xy(xmin, y)[1]
        body += f'<path d="M75 {py:.2f} H895" stroke="#ddd"/><text x="68" y="{py+4:.2f}" text-anchor="end">{y:.4g}</text>'
        x = xmin + (xmax - xmin) * i / 4
        px = xy(x, ymin)[0]
        body += f'<text x="{px:.2f}" y="370" text-anchor="middle">{x:.4g}</text>'
    body += f'<text x="485" y="400" text-anchor="middle">{text(xlabel)}</text><text x="16" y="205" transform="rotate(-90 16 205)" text-anchor="middle">{text(ylabel)}</text>'
    for i, (name, groups) in enumerate(series):
        color = COLORS[i % len(COLORS)]
        body += f'<text x="{75+i*160}" y="48" fill="{color}">{text(name)}</text>'
        for group in groups:
            coords = [xy(x, y) for x, y in group]
            if len(coords) > 1:
                body += f'<polyline points="{" ".join(f"{x:.2f},{y:.2f}" for x, y in coords)}" fill="none" stroke="{color}" stroke-width="1.5"/>'
            for x, y in coords:
                body += f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2" fill="{color}"/>'
    return svg(title, body)


def loss_groups(history, kind):
    groups, current = [], []
    for entry in history:
        if not isinstance(entry, dict):
            continue
        metrics = entry.get(kind)
        value = metrics.get("loss") if isinstance(metrics, dict) else entry.get(kind + "_loss")
        epoch = entry.get("epoch")
        if number(epoch) and number(value):
            current.append((epoch, value))
        elif current:
            groups.append(current)
            current = []
    if current:
        groups.append(current)
    return groups


def comparison(rows):
    rows = [(name, value) for name, value in rows if number(value)]
    if not rows:
        return None
    height = max(130, 75 + 30 * len(rows))
    low, high = min(0, *(v for _, v in rows)), max(0, *(v for _, v in rows))
    span = high - low or 1
    zero = 390 + 500 * ((0 - low) / span)
    body = '<text x="390" y="48">Final validation loss (individual runs)</text>'
    for i, (name, value) in enumerate(rows):
        y = 70 + i * 30
        end = 390 + 500 * ((value - low) / span)
        body += (f'<text x="380" y="{y+5}" text-anchor="end">{text(name)}</text>'
                 f'<rect x="{min(zero,end):.2f}" y="{y-10}" width="{abs(end-zero):.2f}" height="16" fill="#2563eb"/>'
                 f'<text x="{end+5:.2f}" y="{y+4}">{value:.5g}</text>')
    return svg("Validation comparison", body, height)


def render(data, output):
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise ValueError('expected an object with a "results" array')
    output.mkdir(parents=True, exist_ok=True)
    rows, written = [], []
    for index, run in enumerate(data["results"]):
        if not isinstance(run, dict):
            continue
        name = label(run, index)
        history = run.get("history")
        if isinstance(history, list):
            plot = chart(name, [(kind, loss_groups(history, kind)) for kind in ("train", "validation")], "Epoch", "Loss")
            if plot:
                path = output / f"run_{index + 1:03d}.svg"
                path.write_text(plot, encoding="utf-8")
                written.append(path)
        final = run.get("final")
        validation = final.get("validation") if isinstance(final, dict) else None
        value = validation.get("loss") if isinstance(validation, dict) else None
        rows.append((name, value))
    plot = comparison(rows)
    if plot:
        path = output / "validation_comparison.svg"
        path.write_text(plot, encoding="utf-8")
        written.append(path)
    summary = data.get("summary")
    if isinstance(summary, list):
        modes = {}
        for item in summary:
            if not isinstance(item, dict):
                continue
            weight, value = item.get("cross_lane_weight"), item.get("validation_loss_mean")
            if number(weight) and number(value):
                modes.setdefault(str(item.get("d_mode", item.get("variant", "all"))), []).append((weight, value))
        # Individual mode plots avoid imposing a fixed set of variants or colors.
        for index, (mode, points) in enumerate(sorted(modes.items())):
            plot = chart(f"Validation vs cross weight: {mode}", [("validation mean", [sorted(points)])], "Cross-lane weight", "Mean validation loss")
            path = output / f"cross_weight_{index + 1:03d}.svg"
            path.write_text(plot, encoding="utf-8")
            written.append(path)
    return written


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, default=ROOT / "docs/wave_topology_experiment_results.json")
    parser.add_argument("-o", "--output", type=Path, default=Path("wave_experiment_plots"))
    args = parser.parse_args(argv)
    try:
        data = json.loads(args.input.read_text(encoding="utf-8"))
        paths = render(data, args.output)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if not paths:
        print("No plottable data found.", file=sys.stderr)
        return 1
    for path in paths:
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
