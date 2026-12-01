#!/usr/bin/env python3
"""Render benchmark CSV rows as markdown tables, optionally updating a README."""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import sys

TABLE_ORDER = [
    "dense_scaling",
    "batch_scaling",
    "manual_scaling",
    "pinn_scaling",
    "dense_mnist",
    "mnist",
    "simple",
    "sine",
]
SCALING = {"dense_scaling", "batch_scaling", "manual_scaling", "pinn_scaling"}


def warn(message):
    print(f"make_tables: {message}", file=sys.stderr)


def to_int(value):
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    try:
        return int(float(text))
    except ValueError:
        return None


def to_float(value):
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def format_int(value):
    number = to_int(value)
    return "" if number is None else f"{number:,}"


def format_fixed(value, digits):
    number = to_float(value)
    return "" if number is None else f"{number:.{digits}f}"


def format_general(value):
    number = to_float(value)
    return "" if number is None else f"{number:.5g}"


def display_label(row):
    library = (row.get("library") or "").strip() or "unknown"
    if library == "pytorch":
        device = (row.get("device") or "").strip()
        label = f"pytorch {device}" if device else "pytorch"
    else:
        label = library
    threads = to_int(row.get("threads"))
    if threads is not None and threads != 1:
        label += f" ({threads} threads)"
    return label


def add_row(group, benchmark, row):
    train_s = to_float(row.get("train_s"))
    if train_s is None:
        return
    label = display_label(row)
    if benchmark in SCALING:
        depth = to_int(row.get("depth"))
        width = to_int(row.get("width"))
        if depth is None or width is None:
            return
        key = (depth, width)
        if benchmark == "batch_scaling":
            batch = to_int(row.get("batch"))
            if batch is None:
                return
            key = (depth, width, batch)
        group.setdefault(key, {})[label] = row
    else:
        group[label] = row


def read_rows(paths):
    tables = {name: {} for name in TABLE_ORDER}
    missing = []
    for path in paths:
        if not os.path.exists(path):
            warn(f"{path}: file not found")
            missing.append(path)
            continue
        try:
            with open(path, newline="") as handle:
                reader = csv.DictReader(handle)
                if not reader.fieldnames:
                    warn(f"{path}: no CSV header")
                    continue
                for row in reader:
                    benchmark = (row.get("benchmark") or "").strip()
                    if benchmark in tables:
                        add_row(tables[benchmark], benchmark, row)
        except (OSError, csv.Error) as exc:
            warn(f"{path}: {exc}")
    return tables, missing


def render_row(cells):
    return "| " + " | ".join(cells) + " |"


def render_table(header, rows):
    lines = [render_row(header), render_row(["---"] * len(header))]
    lines.extend(render_row(row) for row in rows)
    return "\n".join(lines)


def library_sort_key(label):
    base = label.split(" (", 1)[0]
    if base == "athena":
        return (0, "")
    if base == "neural-fortran":
        return (1, "")
    return (2, label)


def ordered_libraries(configs):
    labels = {label for by_library in configs.values() for label in by_library}
    return sorted(labels, key=library_sort_key)


def render_scaling(benchmark, configs):
    batch_table = benchmark == "batch_scaling"
    libraries = ordered_libraries(configs)
    if benchmark == "pinn_scaling":
        pytorch_labels = [
            label
            for label in libraries
            if label.split(" (", 1)[0].startswith("pytorch")
        ]
        relative_label = pytorch_labels[0] if pytorch_labels else None
        relative_header = (
            f"relative ({relative_label} / athena)" if relative_label else None
        )
    else:
        relative_label = "neural-fortran"
        relative_header = "relative (nf / athena)"
    has_relative = relative_label is not None and any(
        by_library.get("athena") is not None
        and by_library.get(relative_label) is not None
        for by_library in configs.values()
    )
    header = ["depth", "width", "params"]
    if batch_table:
        header += ["batch", "steps"]
    header += [f"{library} (s)" for library in libraries]
    if has_relative:
        header.append(relative_header)

    rows = []
    for key, by_library in configs.items():
        any_row = next(iter(by_library.values()))
        cells = [str(key[0]), str(key[1]), format_int(any_row.get("params"))]
        if batch_table:
            cells += [str(key[2]), format_int(any_row.get("steps"))]
        for library in libraries:
            row = by_library.get(library)
            cells.append(format_fixed(row.get("train_s"), 6) if row else "")

        if has_relative:
            relative = ""
            athena_row = by_library.get("athena")
            other_row = by_library.get(relative_label)
            if athena_row is not None and other_row is not None:
                athena = to_float(athena_row.get("train_s"))
                other = to_float(other_row.get("train_s"))
                if athena and other is not None:
                    digits = 3 if batch_table else 2
                    relative = f"{other / athena:.{digits}f}"
            cells.append(relative)
        rows.append(cells)
    return render_table(header, rows)


def render_small(benchmark, rows):
    ordered = sorted(rows.items(), key=lambda item: library_sort_key(item[0]))
    if benchmark == "dense_mnist":
        header = [
            "library",
            "params",
            "train wall (s)",
            "train CPU (s)",
            "samples/s",
            "test accuracy",
        ]
        body = [
            [
                label,
                format_int(row.get("params")),
                format_fixed(row.get("train_s"), 4),
                format_fixed(row.get("cpu_s"), 4),
                format_int(row.get("samples_per_s")),
                format_fixed(row.get("test_acc"), 4),
            ]
            for label, row in ordered
        ]
    elif benchmark == "mnist":
        header = ["library", "params", "train (s)", "test accuracy"]
        body = [
            [
                label,
                format_int(row.get("params")),
                format_general(row.get("train_s")),
                format_fixed(row.get("test_acc"), 4),
            ]
            for label, row in ordered
        ]
    elif benchmark == "simple":
        header = ["library", "wall (s)", "CPU (s)", "final MSE"]
        body = [
            [
                label,
                format_general(row.get("train_s")),
                format_general(row.get("cpu_s")),
                format_general(row.get("final_mse")),
            ]
            for label, row in ordered
        ]
    else:  # sine
        header = ["library", "train wall (s)", "train CPU (s)", "test MSE"]
        body = [
            [
                label,
                format_general(row.get("train_s")),
                format_general(row.get("cpu_s")),
                format_general(row.get("test_mse")),
            ]
            for label, row in ordered
        ]
    return render_table(header, body)


def render(benchmark, group):
    if benchmark in SCALING:
        return render_scaling(benchmark, group)
    return render_small(benchmark, group)


def marker_pattern(benchmark):
    return re.compile(
        rf"(<!-- BEGIN table:{benchmark} -->\n).*?"
        rf"(<!-- END table:{benchmark} -->)",
        re.DOTALL,
    )


def update_readme(path, tables):
    try:
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
    except OSError as exc:
        warn(f"{path}: {exc}")
        return 1

    original = text
    updated = []
    for benchmark in TABLE_ORDER:
        pattern = marker_pattern(benchmark)
        if tables[benchmark]:
            if not pattern.search(text):
                warn(f"no marker for {benchmark}; table not inserted")
                continue
            table = render(benchmark, tables[benchmark])
            text = pattern.sub(
                lambda match, body=table: (
                    match.group(1) + body + "\n" + match.group(2)
                ),
                text,
            )
            updated.append(benchmark)
        elif pattern.search(text):
            print(f"{benchmark}: no rows, leaving existing block unchanged")

    if text == original:
        print(f"{path} unchanged")
        return 0
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    print(f"Updated {path}: {', '.join(updated)}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="+", help="benchmark CSV file(s)")
    parser.add_argument(
        "--update",
        metavar="README",
        help="replace the marker-delimited tables in this README",
    )
    args = parser.parse_args(argv)

    tables, missing = read_rows(args.csv)
    if not any(tables[benchmark] for benchmark in TABLE_ORDER):
        warn("no benchmark rows found")
        return 1
    if missing:
        return 1
    if args.update:
        return update_readme(args.update, tables)

    blocks = [
        f"### {benchmark}\n\n{render(benchmark, tables[benchmark])}"
        for benchmark in TABLE_ORDER
        if tables[benchmark]
    ]
    print("\n\n".join(blocks))
    return 0


if __name__ == "__main__":
    sys.exit(main())
