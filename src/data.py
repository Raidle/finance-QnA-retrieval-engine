"""Loaders for the FiQA-2018 dataset (BEIR version). See README.md for the data details."""

import ir_datasets

CORPUS_NAME = "beir/fiqa"
VALID_SPLITS = ["train", "dev", "test"]


def _load_split(split):
    """Return the ir_datasets object for a split, with a clear error on typos."""
    if split not in VALID_SPLITS:
        raise ValueError("split must be one of " + str(VALID_SPLITS) + ", got " + repr(split))
    return ir_datasets.load(CORPUS_NAME + "/" + split)


def load_docs():
    """
    Load every answer in the collection.

    Returns:
        dict[str, str]: doc_id -> answer text
    """
    dataset = ir_datasets.load(CORPUS_NAME)
    docs = {}
    for doc in dataset.docs_iter():
        docs[doc.doc_id] = doc.text
    return docs


def load_queries(split):
    """
    Load the queries (questions) for one split.

    Args:
        split: "dev", "test", or "train"

    Returns:
        dict[str, str]: query_id -> question text
    """
    dataset = _load_split(split)
    queries = {}
    for query in dataset.queries_iter():
        queries[query.query_id] = query.text
    return queries


def load_qrels(split):
    """
    Load the human relevance judgments for one split.

    Args:
        split: "dev", "test", or "train"

    Returns:
        dict[str, dict[str, int]]: query_id -> {doc_id: relevance}
        Only judged-relevant docs are listed; any doc not listed counts as non-relevant.
    """
    dataset = _load_split(split)
    qrels = {}
    for qrel in dataset.qrels_iter():
        if qrel.query_id not in qrels:
            qrels[qrel.query_id] = {}
        qrels[qrel.query_id][qrel.doc_id] = qrel.relevance
    return qrels


if __name__ == "__main__":
    # quick sanity check: python -m src.data
    docs = load_docs()
    print("docs:", len(docs))
    for split in ["dev", "test"]:
        queries = load_queries(split)
        qrels = load_qrels(split)
        print(split, "queries:", len(queries), "| queries with qrels:", len(qrels))

    # show one dev query with one of its relevant answers
    dev_queries = load_queries("dev")
    dev_qrels = load_qrels("dev")
    query_id = list(dev_queries.keys())[0]
    relevant_doc = list(dev_qrels[query_id].keys())[0]
    print("\nexample query:", dev_queries[query_id])
    print("a relevant answer:", docs[relevant_doc][:300], "...")
