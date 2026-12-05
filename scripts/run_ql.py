"""Run QL with Dirichlet smoothing over a FiQA split and write a run file."""

import argparse

from src.data import load_queries
from src.ql_dirichlet import search
from src.run_io import write_run


def parse_args():
    """Parse command-line arguments for the QL runner."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--mu", type=float, default=1500.0)
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--output", type=str, default=None)
    return parser.parse_args()


def run_split(queries, k, mu):
    """Score every query in a split and return the run dictionary."""
    results = {}
    for query_id, query_text in queries.items():
        results[query_id] = search(query_text, k=k, mu=mu)
    return results


def main():
    """Run QL-Dirichlet on the chosen split and save results in TREC format."""
    args = parse_args()

    if args.output is None:
        output_path = f"runs/ql_{args.split}.txt"
    else:
        output_path = args.output

    queries = load_queries(args.split)
    run_results = run_split(queries, args.k, args.mu)
    write_run(run_results, output_path, "ql_dirichlet")
    print(f"Wrote {len(run_results)} queries to {output_path} (mu={args.mu})")


if __name__ == "__main__":
    main()