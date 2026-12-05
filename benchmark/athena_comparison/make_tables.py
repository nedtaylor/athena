#!/usr/bin/env python3
"""Render benchmark CSV rows as Markdown tables, optionally updating a README."""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from pathlib import Path

TABLE_ORDER = (
    "dense_scaling",
    "batch_scaling",
    "manual_scaling",
    "pinn_scaling",
    "dense_mnist",
    "mnist",
    "simple",
    "sine",
)

SCALING = set(TABLE_ORDER[:4])

# Order of fields to sort scaling-table rows by (ascending). Fields must be
# keys of the row/config: "batch", "params", "depth", "width". Missing values
# sort last. Anything not listed is a final stable tie-break in insertion order.
SORT_ORDER = ("batch", "params")

# (header, CSV field, format specification)
TABLES = {
    "dense_mnist": [
        ("library", "label", None),
        ("params", "params", ",.0f"),
        ("train wall (s)", "train_s", ".4f"),
        ("train CPU (s)", "cpu_s", ".4f"),
        ("samples/s", "samples_per_s", ",.0f"),
        ("test accuracy", "test_acc", ".4f"),
    ],
    "mnist": [
        ("library", "label", None),
        ("params", "params", ",.0f"),
        ("train (s)", "train_s", ".5g"),
        ("test accuracy", "test_acc", ".4f"),
    ],
    "simple": [
        ("library", "label", None),
        ("wall (s)", "train_s", ".5g"),
        ("CPU (s)", "cpu_s", ".5g"),
        ("final MSE", "final_mse", ".5g"),
    ],
    "sine": [
        ("library", "label", None),
        ("train wall (s)", "train_s", ".5g"),
        ("train CPU (s)", "cpu_s", ".5g"),
        ("test MSE", "test_mse", ".5g"),
    ],
}

SCALING_COLUMNS = [
    ("depth", "depth", None),
    ("width", "width", None),
    ("params", "params", ",.0f"),
]

BATCH_COLUMNS = [
    ("batch", "batch", None),
    ("steps", "steps", ",.0f"),
]


def warn(message):
    print(f"make_tables: {message}", file=sys.stderr)


def number(value):
    """Return a finite float, or None for missing/invalid values."""
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def integer(value):
    value = number(value)
    return int(value) if value is not None else None


def format_value(value, spec=None):
    value = number(value)
    if value is None:
        return ""
    return format(value, spec or "g")


def display_label(row):
    library = (row.get("library") or "").strip() or "unknown"

    if library == "pytorch":
        device = (row.get("device") or "").strip()
        library = f"pytorch {device}" if device else library

    threads = integer(row.get("threads"))
    if threads is not None and threads != 1:
        library += f" ({threads} threads)"

    return library


def library_sort_key(label):
    label = "" if label is None else str(label)
    base = label.split(" (", 1)[0]
    order = {"athena": 0, "neural-fortran": 1}
    return order.get(base, 2), label


def read_rows(paths):
    """Read CSV files and group valid rows by benchmark/configuration."""
    tables = {name: {} for name in TABLE_ORDER}
    missing = []

    for path in paths:
        if not Path(path).is_file():
            warn(f"{path}: file not found")
            missing.append(path)
            continue

        try:
            with open(path, newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)

                if not reader.fieldnames:
                    warn(f"{path}: no CSV header")
                    continue

                for row in reader:
                    benchmark = (row.get("benchmark") or "").strip()
                    if benchmark not in tables:
                        continue

                    if number(row.get("train_s")) is None:
                        continue

                    label = display_label(row)

                    if benchmark in SCALING:
                        depth = integer(row.get("depth"))
                        width = integer(row.get("width"))
                        if depth is None or width is None:
                            continue

                        key = (depth, width)
                        if benchmark == "batch_scaling":
                            batch = integer(row.get("batch"))
                            if batch is None:
                                continue
                            key += (batch,)
                    else:
                        key = ()

                    group = tables[benchmark].setdefault(key, {})
                    group[label] = row

        except (OSError, csv.Error) as exc:
            warn(f"{path}: {exc}")

    return tables, missing


def render_table(columns, rows):
    """Render configured columns and row dictionaries as Markdown."""
    header = [column[0] for column in columns]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]

    for row in rows:
        cells = [
            str(row.get(field, ""))
            if spec is None
            else format_value(row.get(field), spec)
            for _, field, spec in columns
        ]
        lines.append("| " + " | ".join(cells) + " |")

    return "\n".join(lines)


def render_scaling(benchmark, configs):
    libraries = sorted(
        {label for group in configs.values() for label in group},
        key=library_sort_key,
    )

    batch_table = benchmark == "batch_scaling"
    columns = list(SCALING_COLUMNS)

    if batch_table:
        columns += BATCH_COLUMNS

    columns += [(f"{label} (s)", label, ".4f") for label in libraries]

    if benchmark == "pinn_scaling":
        relative_label = next(
            (label for label in libraries if label.startswith("pytorch")),
            None,
        )
        relative_header = (
            f"relative ({relative_label} / athena)" if relative_label else None
        )
        digits = 2
    else:
        relative_label = "neural-fortran"
        relative_header = "relative (nf / athena)"
        digits = 3 if batch_table else 2

    has_relative = relative_label is not None and any(
        "athena" in group and relative_label in group
        for group in configs.values()
    )

    if has_relative:
        columns.append(
            (relative_header, "relative", ".3f")
        )

    def sort_key(item):
        """Ascending sort by the fields named in SORT_ORDER (missing last)."""
        key, group = item
        metadata = group.get("athena") or next(iter(group.values()), {})

        def field(name):
            if name == "batch":
                # Only batch_scaling config keys carry a batch component.
                return key[2] if batch_table else None
            if name == "depth":
                return key[0]
            if name == "width":
                return key[1]
            if name == "params":
                return number(metadata.get("params"))
            return None

        parts = []
        for name in SORT_ORDER:
            value = field(name)
            parts.append((value is None, value if value is not None else 0))
        return tuple(parts)

    rows = []

    for key, group in sorted(configs.items(), key=sort_key):
        metadata = group.get("athena") or next(iter(group.values()))

        row = {
            "depth": key[0],
            "width": key[1],
            "params": metadata.get("params"),
        }

        if batch_table:
            row.update(batch=key[2], steps=metadata.get("steps"))

        for label in libraries:
            row[label] = group.get(label, {}).get("train_s")

        if has_relative:
            athena = number(group.get("athena", {}).get("train_s"))
            other = number(group.get(relative_label, {}).get("train_s"))

            row["relative"] = (
                other / athena
                if athena is not None and athena != 0 and other is not None
                else None
            )

        rows.append(row)

    # Use the same formatting mechanism as the other tables.
    if has_relative:
        columns[-1] = (
            columns[-1][0],
            "relative",
            f".{digits}f",
        )

    return render_table(columns, rows)


def render(benchmark, group):
    if benchmark in SCALING:
        return render_scaling(benchmark, group)

    # Non-scaling benchmarks are stored under a single () key; unwrap it.
    if () in group:
        group = group[()]

    def params_key(row):
        params = number(row.get("params"))
        return (params is None, params if params is not None else 0.0)

    rows = [
        {"label": label, **row}
        for label, row in sorted(
            group.items(),
            key=lambda item: params_key(item[1]),
        )
    ]

    return render_table(TABLES[benchmark], rows)


def marker_pattern(benchmark):
    return re.compile(
        rf"(<!-- BEGIN table:{re.escape(benchmark)} -->\n)"
        rf".*?"
        rf"(<!-- END table:{re.escape(benchmark)} -->)",
        re.DOTALL,
    )


def update_readme(path, tables):
    path = Path(path)

    try:
        original = path.read_text(encoding="utf-8")
    except OSError as exc:
        warn(f"{path}: {exc}")
        return 1

    text = original
    updated = []

    for benchmark in TABLE_ORDER:
        pattern = marker_pattern(benchmark)
        matches = list(pattern.finditer(text))

        if tables[benchmark]:
            if len(matches) != 1:
                warn(
                    f"{benchmark}: expected one marker block, "
                    f"found {len(matches)}; table not updated"
                )
                continue

            table = render(benchmark, tables[benchmark])
            text = pattern.sub(
                lambda match, body=table: (
                    match.group(1) + body + "\n" + match.group(2)
                ),
                text,
                count=1,
            )
            updated.append(benchmark)

        elif matches:
            print(f"{benchmark}: no rows, leaving existing block unchanged")

    if text == original:
        print(f"{path} unchanged")
        return 0

    try:
        path.write_text(text, encoding="utf-8")
    except OSError as exc:
        warn(f"{path}: {exc}")
        return 1

    print(f"Updated {path}: {', '.join(updated)}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="+", help="benchmark CSV file(s)")
    parser.add_argument(
        "--update",
        metavar="README",
        help="replace marker-delimited tables in this README",
    )
    args = parser.parse_args(argv)

    tables, missing = read_rows(args.csv)

    if not any(tables.values()):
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
