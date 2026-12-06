"""Query likelihood ranking with Dirichlet prior smoothing."""

import math

from src.index import load_index
from src.preprocess import tokenize

# Loaded once on the first query so we don't keep reading the pickle file.
_cached_index = None


def get_index():
    """Return the inverted index, loading it from disk the first time."""
    global _cached_index
    if _cached_index is None:
        _cached_index = load_index()
    return _cached_index


def count_query_terms(query, postings):
    """Tokenize the query and count terms that exist in the index."""
    term_counts = {}
    for token in tokenize(query):
        # Skip out-of-vocabulary terms since they have zero collection frequency.
        if token in postings:
            if token in term_counts:
                term_counts[token] += 1
            else:
                term_counts[token] = 1
    return term_counts


def score_candidates(term_counts, index, mu):
    """Compute Dirichlet-smoothed log-likelihood scores for candidate docs."""
    postings = index["postings"]
    collection_freq = index["cf"]
    doc_lengths = index["doc_lengths"]
    total_tokens = index["total_tokens"]

    doc_scores = {}
    total_query_len = 0
    background_sum = 0.0

    # Score matched terms through the postings lists instead of scanning all docs.
    for term, query_count in term_counts.items():
        collection_prob = collection_freq[term] / total_tokens
        total_query_len += query_count
        background_sum += query_count * math.log(collection_prob)
        denom = mu * collection_prob

        for doc_id, tf in postings[term]:
            term_contrib = query_count * math.log(1.0 + (tf / denom))
            if doc_id in doc_scores:
                doc_scores[doc_id] += term_contrib
            else:
                doc_scores[doc_id] = term_contrib

    # Add the document length smoothing factor and background term.
    for doc_id in doc_scores:
        doc_len = doc_lengths[doc_id]
        length_factor = total_query_len * math.log(mu / (doc_len + mu))
        doc_scores[doc_id] = doc_scores[doc_id] + length_factor + background_sum

    return doc_scores


def search(query, k=100, mu=1500.0):
    """Rank docs for a query using QL with Dirichlet smoothing and return top k."""
    index = get_index()
    term_counts = count_query_terms(query, index["postings"])
    if len(term_counts) == 0:
        return []

    doc_scores = score_candidates(term_counts, index, mu)

    # Break score ties by doc_id so repeated runs return the same order.
    ranked = sorted(doc_scores.items(), key=lambda pair: (-pair[1], pair[0]))
    return ranked[:k]


if __name__ == "__main__":
    from src.data import load_docs

    docs = load_docs()
    sample_query = "should I pay off student loans or invest?"
    print("query:", sample_query, "\n")
    for rank, (doc_id, score) in enumerate(search(sample_query, k=5), start=1):
        snippet = docs[doc_id][:200].replace("\n", " ")
        print(f"{rank}. doc {doc_id}  score {score:.3f}")
        print(f"   {snippet}...\n")