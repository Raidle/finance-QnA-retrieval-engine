"""Okapi BM25 ranking over the inverted index. See README.md."""

import math

from src.index import load_index
from src.preprocess import tokenize

# Loaded on first search and reused, so repeated searches don't reload the pickle.
_index = None


def get_index():
    """Return the index, loading it from disk the first time."""
    global _index
    if _index is None:
        _index = load_index()
    return _index


def idf(term, index):
    """BM25 IDF. The +1 inside the log keeps it positive even for very common terms (Lucene's variant)."""
    n = index["num_docs"]
    df = index["df"][term]
    return math.log(1 + (n - df + 0.5) / (df + 0.5))


def search_weighted(term_weights, k=100, k1=1.2, b=0.75):
    """
    Rank docs for a weighted query {term: weight}. Terms must already be tokenized.
    Each term's BM25 score is multiplied by its weight (used by RM3).
    Returns the top k as [(doc_id, score)], highest first.
    """
    index = get_index()
    avg_len = index["avg_doc_length"]
    scores = {}

    # term-at-a-time: only docs in some query term's postings list ever get a score
    for term, weight in term_weights.items():
        if term not in index["postings"]:
            continue
        term_idf = idf(term, index)
        for doc_id, tf in index["postings"][term]:
            doc_len = index["doc_lengths"][doc_id]
            # k1 saturates repeated terms; b controls how much long docs are penalized
            norm = k1 * (1 - b + b * doc_len / avg_len)
            term_score = term_idf * tf * (k1 + 1) / (tf + norm)
            scores[doc_id] = scores.get(doc_id, 0.0) + weight * term_score

    # sort by score, breaking ties by doc_id so runs are repeatable
    ranked = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
    return ranked[:k]


def search(query, k=100, k1=1.2, b=0.75):
    """Rank docs for a raw query string. Returns the top k as [(doc_id, score)], highest first."""
    term_weights = {}
    for term in tokenize(query):
        # a word repeated in the query counts more
        term_weights[term] = term_weights.get(term, 0) + 1
    return search_weighted(term_weights, k, k1, b)


if __name__ == "__main__":
    # quick check: python -m src.bm25
    from src.data import load_docs
    docs = load_docs()
    query = "should I pay off student loans or invest?"
    print("query:", query, "\n")
    for rank, (doc_id, score) in enumerate(search(query, k=5), start=1):
        print("%d. doc %s  score %.3f" % (rank, doc_id, score))
        print("   " + docs[doc_id][:200].replace("\n", " ") + "...\n")
