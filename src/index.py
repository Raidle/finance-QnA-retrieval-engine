"""Inverted index: build, save, and load. See README.md for the structure."""

import os
import pickle

from src.preprocess import tokenize

# Saved under data/ (gitignored), found relative to the repo root so it works from any folder.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_INDEX_PATH = os.path.join(REPO_ROOT, "data", "index.pkl")


def build_index(docs):
    """Build the inverted index from {doc_id: text}. Returns a plain dict (keys in README)."""
    postings = {}
    doc_lengths = {}

    for doc_id, text in docs.items():
        terms = tokenize(text)
        doc_lengths[doc_id] = len(terms)

        # count each term once per doc so the postings list has one entry per (term, doc)
        term_counts = {}
        for term in terms:
            term_counts[term] = term_counts.get(term, 0) + 1

        for term, count in term_counts.items():
            if term not in postings:
                postings[term] = []
            postings[term].append((doc_id, count))

    df = {}
    cf = {}
    for term, plist in postings.items():
        df[term] = len(plist)
        total = 0
        for doc_id, count in plist:
            total += count
        cf[term] = total

    num_docs = len(doc_lengths)
    total_tokens = sum(doc_lengths.values())

    return {
        "postings": postings,
        "df": df,
        "cf": cf,
        "doc_lengths": doc_lengths,
        "avg_doc_length": total_tokens / num_docs,
        "num_docs": num_docs,
        "total_tokens": total_tokens,
    }


def save_index(index, path=DEFAULT_INDEX_PATH):
    """Pickle the index to disk, creating the folder if needed."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(index, f)


def load_index(path=DEFAULT_INDEX_PATH):
    """Load the saved index. Run `python -m src.index` first if it doesn't exist."""
    if not os.path.exists(path):
        raise FileNotFoundError("No index at " + path + ". Run: python -m src.index")
    with open(path, "rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    # build and save the index: python -m src.index
    import time
    from src.data import load_docs

    start = time.time()
    index = build_index(load_docs())
    save_index(index)
    print("built and saved in %.1fs -> %s (%.1f MB)" % (
        time.time() - start, DEFAULT_INDEX_PATH, os.path.getsize(DEFAULT_INDEX_PATH) / 1e6))
    print("docs:", index["num_docs"], "| vocab:", len(index["postings"]),
          "| total_tokens:", index["total_tokens"], "| avg_doc_length: %.1f" % index["avg_doc_length"])
