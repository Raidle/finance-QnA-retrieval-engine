"""Grid-search mu for QL-Dirichlet on the dev split."""

import argparse
import csv
import os

from src.data import load_qrels, load_queries
from src.evaluate import evaluate_run
from src.ql_dirichlet import search

MU_CANDIDATES = [100, 250, 500, 750, 1000, 1500, 2000, 2500, 3000, 4000, 5000]


def parse_args():
    """Parse command-line arguments for QL tuning."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--metric", choices=["ndcg@10", "map"], default="ndcg@10")
    return parser.parse_args()


def evaluate_mu(mu, queries, qrels):
    """Run QL-Dirichlet with a single mu value on dev and return metrics."""
    run_results = {}
    for query_id, query_text in queries.items():
        run_results[query_id] = search(query_text, k=100, mu=mu)
    return evaluate_run(run_results, qrels)


def save_csv(csv_path, rows):
    """Write tuning results to a CSV file."""
    os.makedirs("runs", exist_ok=True)
    with open(csv_path, "w", newline="") as out_file:
        writer = csv.writer(out_file)
        writer.writerow(["mu", "ndcg@10", "map"])
        for row in rows:
            writer.writerow(row)


def main():
    """Test all mu values on dev, save the table, and print the best setting."""
    args = parse_args()

    # Keep tuning strictly on dev so test stays untouched.
    queries = load_queries("dev")
    qrels = load_qrels("dev")

    best_mu = None
    best_score = -1.0
    rows = []

    for mu in MU_CANDIDATES:
        metrics = evaluate_mu(mu, queries, qrels)
        ndcg = metrics["ndcg@10"]
        map_score = metrics["map"]
        rows.append((mu, ndcg, map_score))
        print(f"mu={mu}  ndcg@10={ndcg:.4f}  map={map_score:.4f}")

        target_score = metrics[args.metric]
        if target_score > best_score:
            best_score = target_score
            best_mu = mu

    csv_path = "runs/tune_ql_dev.csv"
    save_csv(csv_path, rows)

    print(f"\nBest by {args.metric}: mu={best_mu} ({best_score:.4f})")
    print(f"Saved results to {csv_path}")
    print(f"Final test command: python -m scripts.run_ql --split test --mu {best_mu}")


if __name__ == "__main__":
    main()