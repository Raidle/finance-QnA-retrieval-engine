import argparse
from src import bm25, ql_dirichlet, rm3
from src.data import load_docs

parser = argparse.ArgumentParser()
parser.add_argument("--ranker", default="bm25", choices=["bm25", "ql", "rm3"])
parser.add_argument("--k", type=int, default=5)
args = parser.parse_args()
if args.ranker == "bm25":
    search = bm25.search
elif args.ranker == "ql":
    search = ql_dirichlet.search
else:
    search = rm3.search
print("loading answers...")
docs = load_docs()
while True:
    question = input("\nAsk a finance question (press Enter to quit): ")
    if question.strip() == "":
        break
    results = search(question, k=args.k)
    if len(results) == 0:
        print("No matching answers.")
    rank = 1
    for doc_id, score in results:
        print("\n#%d  (doc %s, score %.3f)" % (rank, doc_id, score))
        print(docs[doc_id][:300])
        rank = rank + 1
