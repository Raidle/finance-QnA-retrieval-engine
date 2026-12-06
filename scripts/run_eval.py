"""Evaluate run files on a split and print a comparison table. See README.md.

Run: python -m scripts.run_eval --split dev [--runs runs/bm25_dev.txt runs/ql_dev.txt ...]
"""

import argparse
import os

from src.data import load_qrels
from src.evaluate import evaluate_run
from src.run_io import read_run

METHODS = ["bm25", "ql", "rm3"]


def parse_args():
    """Parse command-line arguments for the evaluation script."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--runs", nargs="+", default=None,
                        help="run files to compare (default: runs/<method>_<split>.txt for bm25, ql, rm3)")
    return parser.parse_args()


def default_run_paths(split):
    """Return the run file each run script writes by default for this split."""
    paths = []
    for method in METHODS:
        paths.append("runs/%s_%s.txt" % (method, split))
    return paths


def print_table(rows, metric_names):
    """Print one row per run file and one column per metric."""
    name_width = 10
    for name, metrics in rows:
        name_width = max(name_width, len(name))

    header = "method".ljust(name_width)
    for metric in metric_names:
        header += "  " + metric.rjust(8)
    print(header)
    print("-" * len(header))

    for name, metrics in rows:
        line = name.ljust(name_width)
        for metric in metric_names:
            line += "  " + ("%.4f" % metrics[metric]).rjust(8)
        print(line)


def main():
    """Score every run file against the split's qrels and print the table."""
    args = parse_args()
    run_paths = args.runs or default_run_paths(args.split)
    qrels = load_qrels(args.split)

    rows = []
    for path in run_paths:
        # a method that hasn't been run yet shouldn't stop the others from being compared
        if not os.path.exists(path):
            print("skipping %s (not found)" % path)
            continue
        run = read_run(path)
        name = os.path.splitext(os.path.basename(path))[0]
        rows.append((name, evaluate_run(run, qrels)))

    if len(rows) == 0:
        print("no run files found. Make them first, e.g. python -m scripts.run_bm25 --split " + args.split)
        return

    print("\n%s split, %d queries (a query with no results counts as 0)\n" % (args.split, len(qrels)))
    metric_names = list(rows[0][1].keys())
    print_table(rows, metric_names)


if __name__ == "__main__":
    main()
