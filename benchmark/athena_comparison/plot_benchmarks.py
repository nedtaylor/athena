#!/usr/bin/env python3
"""Plot benchmark CSV rows produced by the Fortran and PyTorch benchmarks."""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from collections import defaultdict

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple


def read_rows(paths, metric, benchmark_filter, style_by=None, group_by_threads=False):
    """Return {benchmark: {series_label: [(params, metric, style_value)]}}."""
    grouped = defaultdict(lambda: defaultdict(list))
    for path in paths:
        if not os.path.exists(path):
            print(f"warning: {path}: file not found", file=sys.stderr)
            continue
        try:
            with open(path, newline="") as handle:
                reader = csv.DictReader(handle)
                if not reader.fieldnames:
                    print(f"warning: {path}: no CSV header", file=sys.stderr)
                    continue
                if "params" not in reader.fieldnames or metric not in reader.fieldnames:
                    print(
                        f"warning: {path}: missing 'params' or '{metric}' column",
                        file=sys.stderr,
                    )
                    continue
                if style_by and style_by not in reader.fieldnames:
                    print(
                        f"warning: {path}: missing '{style_by}' column",
                        file=sys.stderr,
                    )
                    continue
                for row in reader:
                    benchmark = (row.get("benchmark") or "").strip()
                    if not benchmark:
                        continue
                    if benchmark_filter and benchmark != benchmark_filter:
                        continue
                    try:
                        params = float(row["params"])
                        value = float(row[metric])
                    except (TypeError, ValueError):
                        continue
                    if not (math.isfinite(params) and math.isfinite(value)):
                        continue
                    if params <= 0 or value <= 0:
                        continue
                    library = (row.get("library") or "").strip() or "unknown"
                    device = (row.get("device") or "").strip()
                    threads = (row.get("threads") or "").strip()
                    # Only fold threads into the system label when explicitly
                    # requested (legacy behavior); otherwise it is a free
                    # dimension available to --style-by.
                    if group_by_threads and threads:
                        unit = "thread" if threads == "1" else "threads"
                        threads = f"{threads} {unit}"
                    else:
                        threads = ""
                    details = [part for part in (device, threads) if part]
                    label = (
                        f"{library} ({', '.join(details)})" if details else library
                    )
                    style_value = None
                    if style_by:
                        style_value = (row.get(style_by) or "").strip()
                    grouped[benchmark][label].append((params, value, style_value))
        except (OSError, csv.Error) as exc:
            print(f"warning: {path}: {exc}", file=sys.stderr)
    return grouped


def _linestyle_sequence(n):
    """Return n linestyles ordered most-solid -> least-solid."""
    base = [
        "-",                      # solid
        # "-.",                     # dash-dot
        (0, (5, 2)),              # long dashes
        # "--",                     # dashed
        (0, (3, 2)),              # medium dashes
        (0, (2, 2)),              # short dashes
        (0, (1, 1.5)),            # sparse dots
        (0, (1, 3)),              # sparser dots
        (0, (4, 1, 1, 1)),        # dash-dot (wide)
        ":",                      # dotted
    ]
    if n <= len(base):
        return base[:n]
    # Extend with progressively sparser dash patterns if more are needed.
    extra = []
    i = 4
    while len(base) + len(extra) < n:
        extra.append((0, (max(1, i), 1 + i)))
        i += 1
    return base + extra[: n - len(base)]

def plot(grouped, metric, output, style_by=None):
    benchmarks = sorted(grouped)
    if not benchmarks:
        print("No plottable rows found (missing params or metric).", file=sys.stderr)
        return 1

    marker_cycle = ["o", "s", "^", "D", "v", "P", "X", "*"]
    color_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    # Figure size depends ONLY on the data (one row per benchmark), not the
    # legend. Height is fixed per benchmark; width leaves room for the
    # out-of-axes legend so it never shrinks the plot area.
    n_bench = len(benchmarks)
    fig, axes = plt.subplots(
        n_bench, 1, figsize=(11, max(3.6 * n_bench, 3.6)), squeeze=False
    )

    # Legend proxy data, collected once (style keys are global across benchmarks
    # so the legend is identical in every subplot).
    all_style_keys = set()
    for benchmark in benchmarks:
        for points in grouped[benchmark].values():
            for _, _, s in points:
                all_style_keys.add(s if s is not None else "")
    style_keys_sorted = sorted(
        all_style_keys, key=lambda k: (k == "", _to_float_or_str(k))
    )
    linestyles = _linestyle_sequence(len(style_keys_sorted)) if style_by else []

    for ax, benchmark in zip(axes[:, 0], benchmarks):
        series = grouped[benchmark]
        for index, label in enumerate(sorted(series)):
            points = series[label]
            marker = marker_cycle[index % len(marker_cycle)]
            color = color_cycle[index % len(color_cycle)]

            if style_by:
                by_style = defaultdict(list)
                for p, v, s in points:
                    by_style[s if s is not None else ""].append((p, v))
                for style_index, style_value in enumerate(
                    sorted(by_style, key=lambda k: (k == "", _to_float_or_str(k)))
                ):
                    styled_points = sorted(by_style[style_value])
                    xs = [p for p, _ in styled_points]
                    ys = [v for _, v in styled_points]
                    ls = linestyles[style_index % len(linestyles)]
                    ax.loglog(xs, ys, marker=marker, linestyle=ls, color=color)
            else:
                sorted_points = sorted((p, v) for p, v, _ in points)
                xs = [p for p, _ in sorted_points]
                ys = [v for _, v in sorted_points]
                ax.loglog(xs, ys, marker=marker, color=color)

        ax.set_title(benchmark)
        ax.set_xlabel("Parameters")
        ax.set_ylabel(metric)
        ax.grid(True, which="both", alpha=0.3)

    # ---- Legend (outside axes, does not affect figsize/plot area) ----
    labels_sorted = sorted({label for b in benchmarks for label in grouped[b]})
    # Grey line handles for each style value, shared across systems.
    grey_style_handles = [
        Line2D([], [], color="0.5", linestyle=linestyles[i])
        for i in range(len(style_keys_sorted))
    ] if style_by else []
    grey_style_labels = [
        f"{style_by}={k}" if k not in (None, "") else f"{style_by}=(none)"
        for k in style_keys_sorted
    ] if style_by else []

    system_handles = []
    system_labels = []
    for index, label in enumerate(labels_sorted):
        marker = marker_cycle[index % len(marker_cycle)]
        color = color_cycle[index % len(color_cycle)]
        system_handles.append(
            Line2D([], [], color=color, marker=marker, linestyle="None")
        )
        system_labels.append(label)

    if style_by:
        # One row per system: [system handle, grey line per style value].
        tuple_handles = []
        tuple_labels = []
        for sys_handle, sys_label in zip(system_handles, system_labels):
            tuple_handles.append(tuple([sys_handle]))   # or just sys_handle
            tuple_labels.append(sys_label)
        # Header row for the style columns is conveyed by a separate legend.
        legend = axes[0, 0].legend(
            tuple_handles,
            tuple_labels,
            handler_map={tuple: HandlerTuple(ndivide=None, pad=0.6)},
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            borderaxespad=0.0,
            fontsize="small",
            title="system  |  linestyle per " + style_by,
        )
        # Second legend to label the grey style columns.
        style_legend = axes[0, 0].legend(
            grey_style_handles,
            grey_style_labels,
            loc="upper left",
            bbox_to_anchor=(1.02, 0.55),
            borderaxespad=0.0,
            fontsize="small",
            title=style_by,
        )
        axes[0, 0].add_artist(legend)
    else:
        axes[0, 0].legend(
            system_handles,
            system_labels,
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            borderaxespad=0.0,
            fontsize="small",
            title="system",
        )

    fig.suptitle(f"Benchmark comparison: {metric}")
    # Reserve right margin for the legend; bottom/top for suptitle.
    fig.tight_layout(rect=(0, 0, 0.78, 0.96))
    parent = os.path.dirname(output)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fig.savefig(output, dpi=150)
    print(f"Wrote {output}")
    plt.close(fig)
    return 0


def _to_float_or_str(value):
    try:
        return (0, float(value))
    except (TypeError, ValueError):
        return (1, value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="+", help="benchmark CSV file(s)")
    parser.add_argument(
        "--metric", default="samples_per_s", help="metric column to plot"
    )
    parser.add_argument(
        "--benchmark", default=None, help="only plot this benchmark value"
    )
    parser.add_argument(
        "--output", default="results/benchmarks.png", help="output image path"
    )
    parser.add_argument(
        "--style-by",
        default=None,
        help="column used to vary linestyle per unique value (e.g. batch_size)",
    )
    parser.add_argument(
        "--group-by-threads",
        action="store_true",
        help=(
            "append the 'threads' column to the system label (legacy behavior); "
            "by default threads is independent and can be used via --style-by"
        ),
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    grouped = read_rows(
        args.csv,
        args.metric,
        args.benchmark,
        args.style_by,
        args.group_by_threads,
    )
    return plot(grouped, args.metric, args.output, args.style_by)


if __name__ == "__main__":
    sys.exit(main())
