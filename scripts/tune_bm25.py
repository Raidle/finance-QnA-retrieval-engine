"""Grid search BM25 k1 and b on the dev split. Never runs on test.

Run: python -m scripts.tune_bm25 [--metric ndcg@10]
Needs evaluate_run(run, qrels) from src/evaluate.py (Anjay + Hamza).
"""

import argparse
import csv
import os
import time

from src.bm25 import search, get_index
from src.data import load_queries, load_qrels
from src.evaluate import evaluate_run

K1_VALUES = [0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1]
B_VALUES = [0.3, 0.45, 0.6, 0.75, 0.9]
OUT_PATH = "runs/tune_bm25_dev.csv"

parser = argparse.ArgumentParser()
parser.add_argument("--metric", default="ndcg@10", help="metric to pick the best setting by")
parser.add_argument("--k", type=int, default=100, help="results per query")
args = parser.parse_args()

# split is fixed to dev on purpose: tuning on test would make the final numbers meaningless
queries = load_queries("dev")
qrels = load_qrels("dev")
get_index()

results = []
start = time.time()
for k1 in K1_VALUES:
    for b in B_VALUES:
        run = {}
        for query_id, text in queries.items():
            run[query_id] = search(text, k=args.k, k1=k1, b=b)
        metrics = evaluate_run(run, qrels)
        results.append((k1, b, metrics))
        print("k1=%.2f b=%.2f  %s" % (k1, b, "  ".join("%s=%.4f" % (m, v) for m, v in metrics.items())))

print("\n%d settings in %.0fs" % (len(results), time.time() - start))

# save every setting so the writeup can show the full grid
metric_names = list(results[0][2].keys())
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
with open(OUT_PATH, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["k1", "b"] + metric_names)
    for k1, b, metrics in results:
        writer.writerow([k1, b] + [metrics[m] for m in metric_names])
print("wrote", OUT_PATH)

best_k1, best_b, best_metrics = results[0]
for k1, b, metrics in results:
    if metrics[args.metric] > best_metrics[args.metric]:
        best_k1, best_b, best_metrics = k1, b, metrics

default_metrics = None
for k1, b, metrics in results:
    if k1 == 1.2 and b == 0.75:
        default_metrics = metrics

print("\nbest by %s: k1=%g b=%g -> %.4f (default k1=1.2 b=0.75 -> %.4f)" % (
    args.metric, best_k1, best_b, best_metrics[args.metric], default_metrics[args.metric]))
print("final test run: python -m scripts.run_bm25 --split test --k1 %g --b %g" % (best_k1, best_b))
