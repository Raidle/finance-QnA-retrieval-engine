"""BM25 with RM3 pseudo-relevance feedback query expansion."""

from src import bm25
from src.data import load_docs
from src.preprocess import tokenize

# Loaded once on the first feedback pass and reused across queries.
_cached_docs = None


def get_docs():
    """Return the document text dictionary, loading it the first time."""
    global _cached_docs
    if _cached_docs is None:
        _cached_docs = load_docs()
    return _cached_docs


def count_terms(tokens):
    """Return a {term: count} dictionary for a list of tokens."""
    counts = {}
    for token in tokens:
        if token in counts:
            counts[token] += 1
        else:
            counts[token] = 1
    return counts


def build_query_model(tokens):
    """Build the normalized original query model P(w | Q)."""
    query_len = len(tokens)
    query_model = {}
    for token in tokens:
        weight = 1.0 / query_len
        if token in query_model:
            query_model[token] += weight
        else:
            query_model[token] = weight
    return query_model


def compute_rm1_weights(feedback_results, docs):
    """Estimate the RM1 term distribution over the top feedback documents."""
    total_bm25_score = 0.0
    for doc_id, score in feedback_results:
        total_bm25_score += score

    rm1_weights = {}
    num_feedback = len(feedback_results)

    for doc_id, score in feedback_results:
        doc_tokens = tokenize(docs[doc_id])
        doc_len = len(doc_tokens)
        if doc_len == 0:
            continue

        # Normalize BM25 scores linearly so the top doc does not drown out the rest.
        if total_bm25_score > 0:
            doc_weight = score / total_bm25_score
        else:
            doc_weight = 1.0 / num_feedback

        term_counts = count_terms(doc_tokens)
        for term, tf in term_counts.items():
            term_prob = tf / doc_len
            added_weight = doc_weight * term_prob
            if term in rm1_weights:
                rm1_weights[term] += added_weight
            else:
                rm1_weights[term] = added_weight

    return rm1_weights


def combine_models(query_model, rm1_weights, fb_terms, orig_weight):
    """Keep top fb_terms from RM1 and interpolate with the original query."""
    sorted_rm1 = sorted(rm1_weights.items(), key=lambda pair: (-pair[1], pair[0]))
    top_terms = sorted_rm1[:fb_terms]

    top_weight_sum = 0.0
    for term, weight in top_terms:
        top_weight_sum += weight

    combined = {}
    for term, weight in query_model.items():
        combined[term] = orig_weight * weight

    # Re-normalize the kept expansion terms so orig_weight sets the actual mix.
    if top_weight_sum > 0:
        expansion_share = 1.0 - orig_weight
        for term, weight in top_terms:
            normalized_weight = weight / top_weight_sum
            added = expansion_share * normalized_weight
            if term in combined:
                combined[term] += added
            else:
                combined[term] = added

    return combined


def expand_query(query, fb_docs=10, fb_terms=15, orig_weight=0.5, k1=1.2, b=0.75):
    """Return the RM3 expanded {term: weight} dictionary for a raw query."""
    tokens = tokenize(query)
    if len(tokens) == 0:
        return {}

    query_model = build_query_model(tokens)

    # Skip the feedback pass when no expansion is requested.
    if orig_weight >= 1.0 or fb_docs <= 0 or fb_terms <= 0:
        return query_model

    feedback_results = bm25.search(query, k=fb_docs, k1=k1, b=b)
    if len(feedback_results) == 0:
        return query_model

    docs = get_docs()
    rm1_weights = compute_rm1_weights(feedback_results, docs)
    return combine_models(query_model, rm1_weights, fb_terms, orig_weight)


def search(query, k=100, fb_docs=10, fb_terms=15, orig_weight=0.5, k1=1.2, b=0.75):
    """Rank docs using BM25 + RM3 query expansion and return top k."""
    expanded_terms = expand_query(
        query,
        fb_docs=fb_docs,
        fb_terms=fb_terms,
        orig_weight=orig_weight,
        k1=k1,
        b=b,
    )
    if len(expanded_terms) == 0:
        return []
    return bm25.search_weighted(expanded_terms, k=k, k1=k1, b=b)


if __name__ == "__main__":
    docs = get_docs()
    sample_query = "should I pay off student loans or invest?"
    print("query:", sample_query, "\n")
    for rank, (doc_id, score) in enumerate(search(sample_query, k=5), start=1):
        snippet = docs[doc_id][:200].replace("\n", " ")
        print(f"{rank}. doc {doc_id}  score {score:.3f}")
        print(f"   {snippet}...\n")