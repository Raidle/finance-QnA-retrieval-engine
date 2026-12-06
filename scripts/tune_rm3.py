"""Grid-search RM3 hyperparameters on the dev split."""

import argparse
import csv
import os

from src.data import load_qrels, load_queries
from src.evaluate import evaluate_run
from src.rm3 import search

FB_DOCS_LIST = [5, 10, 20]
FB_TERMS_LIST = [10, 15, 20]
ORIG_WEIGHT_LIST = [0.4, 0.5, 0.6, 0.7]


def parse_args():
    """Parse command-line arguments for RM3 tuning."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--metric", choices=["ndcg@10", "map"], default="ndcg@10")
    parser.add_argument("--k1", type=float, default=1.2)
    parser.add_argument("--b", type=float, default=0.75)
    return parser.parse_args()


def evaluate_setting(fb_docs, fb_terms, orig_weight, k1, b, queries, qrels):
    """Run BM25 + RM3 for one parameter setting on dev and return metrics."""
    run_results = {}
    for query_id, query_text in queries.items():
        run_results[query_id] = search(
            query_text,
            k=100,
            fb_docs=fb_docs,
            fb_terms=fb_terms,
            orig_weight=orig_weight,
            k1=k1,
            b=b,
        )
    return evaluate_run(run_results, qrels)


def save_csv(csv_path, rows):
    """Write tuning results to a CSV file."""
    os.makedirs("runs", exist_ok=True)
    with open(csv_path, "w", newline="") as out_file:
        writer = csv.writer(out_file)
        writer.writerow(["fb_docs", "fb_terms", "orig_weight", "ndcg@10", "map"])
        for row in rows:
            writer.writerow(row)


def main():
    """Test all RM3 parameter settings on dev and print the best one."""
    args = parse_args()

    # Keep tuning strictly on dev so test stays untouched.
    queries = load_queries("dev")
    qrels = load_qrels("dev")

    best_params = None
    best_score = -1.0
    rows = []

    for fb_docs in FB_DOCS_LIST:
        for fb_terms in FB_TERMS_LIST:
            for orig_weight in ORIG_WEIGHT_LIST:
                metrics = evaluate_setting(
                    fb_docs,
                    fb_terms,
                    orig_weight,
                    args.k1,
                    args.b,
                    queries,
                    qrels,
                )
                ndcg = metrics["ndcg@10"]
                map_score = metrics["map"]
                rows.append((fb_docs, fb_terms, orig_weight, ndcg, map_score))
                print(
                    f"fb_docs={fb_docs}  fb_terms={fb_terms}  orig_weight={orig_weight}  "
                    f"ndcg@10={ndcg:.4f}  map={map_score:.4f}"
                )

                target_score = metrics[args.metric]
                if target_score > best_score:
                    best_score = target_score
                    best_params = (fb_docs, fb_terms, orig_weight)

    csv_path = "runs/tune_rm3_dev.csv"
    save_csv(csv_path, rows)

    best_docs, best_terms, best_weight = best_params
    print(
        f"\nBest by {args.metric}: fb_docs={best_docs}, "
        f"fb_terms={best_terms}, orig_weight={best_weight} ({best_score:.4f})"
    )
    print(f"Saved results to {csv_path}")
    print(
        f"Final test command: python -m scripts.run_rm3 --split test "
        f"--fb-docs {best_docs} --fb-terms {best_terms} "
        f"--orig-weight {best_weight} --k1 {args.k1} --b {args.b}"
    )


if __name__ == "__main__":
    main()