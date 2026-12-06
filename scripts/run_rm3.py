"""Run BM25 + RM3 over a FiQA split and write a run file."""

import argparse

from src.data import load_queries
from src.rm3 import search
from src.run_io import write_run


def parse_args():
    """Parse command-line arguments for the RM3 runner."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--fb-docs", type=int, default=10)
    parser.add_argument("--fb-terms", type=int, default=15)
    parser.add_argument("--orig-weight", type=float, default=0.5)
    parser.add_argument("--k1", type=float, default=1.2)
    parser.add_argument("--b", type=float, default=0.75)
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--output", type=str, default=None)
    return parser.parse_args()


def run_split(queries, args):
    """Score every query in a split with RM3 and return the run dictionary."""
    results = {}
    for query_id, query_text in queries.items():
        results[query_id] = search(
            query_text,
            k=args.k,
            fb_docs=args.fb_docs,
            fb_terms=args.fb_terms,
            orig_weight=args.orig_weight,
            k1=args.k1,
            b=args.b,
        )
    return results


def main():
    """Run BM25 + RM3 on the chosen split and save results in TREC format."""
    args = parse_args()

    if args.output is None:
        output_path = f"runs/rm3_{args.split}.txt"
    else:
        output_path = args.output

    queries = load_queries(args.split)
    run_results = run_split(queries, args)
    write_run(run_results, output_path, "bm25_rm3")
    print(
        f"Wrote {len(run_results)} queries to {output_path} "
        f"(fb_docs={args.fb_docs}, fb_terms={args.fb_terms}, "
        f"orig_weight={args.orig_weight}, k1={args.k1}, b={args.b})"
    )


if __name__ == "__main__":
    main()