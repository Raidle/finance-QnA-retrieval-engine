"""Run BM25 on every query in a split and write a TREC run file.

Run: python -m scripts.run_bm25 --split dev [--k1 1.2 --b 0.75 --k 100]
"""

import argparse
import time

from src.bm25 import search, get_index
from src.data import load_queries
from src.run_io import write_run

parser = argparse.ArgumentParser()
parser.add_argument("--split", default="dev", choices=["dev", "test"])
parser.add_argument("--k1", type=float, default=1.2)
parser.add_argument("--b", type=float, default=0.75)
parser.add_argument("--k", type=int, default=100, help="results per query")
parser.add_argument("--out", default=None, help="default: runs/bm25_<split>.txt")
args = parser.parse_args()

out_path = args.out or "runs/bm25_%s.txt" % args.split
run_name = "bm25_k1=%g_b=%g" % (args.k1, args.b)

get_index()  # load once up front so the timing below is just ranking
queries = load_queries(args.split)

start = time.time()
run = {}
for query_id, text in queries.items():
    run[query_id] = search(text, k=args.k, k1=args.k1, b=args.b)
print("ranked %d queries in %.1fs" % (len(queries), time.time() - start))

write_run(run, out_path, run_name)
print("wrote", out_path)
