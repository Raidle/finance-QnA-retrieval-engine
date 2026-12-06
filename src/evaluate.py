import math


def average_precision(ranked_doc_ids, relevant_doc_ids):
    if len(relevant_doc_ids) == 0:
        return 0.0
    hits = 0
    total = 0.0
    position = 1
    for doc_id in ranked_doc_ids:
        if doc_id in relevant_doc_ids:
            hits = hits + 1
            total = total + hits / position
        position = position + 1
    return total / len(relevant_doc_ids)


def ndcg_at_10(ranked_doc_ids, relevant_doc_ids):
    dcg = 0.0
    position = 1
    for doc_id in ranked_doc_ids[:10]:
        if doc_id in relevant_doc_ids:
            dcg = dcg + 1 / math.log2(position + 1)
        position = position + 1
    ideal_count = min(10, len(relevant_doc_ids))
    ideal_dcg = 0.0
    for position in range(1, ideal_count + 1):
        ideal_dcg = ideal_dcg + 1 / math.log2(position + 1)
    if ideal_dcg == 0:
        return 0.0
    return dcg / ideal_dcg


def evaluate_run(run, qrels):
    total_ap = 0.0
    total_ndcg = 0.0
    for query_id in qrels:
        relevant_doc_ids = qrels[query_id]
        results = run.get(query_id, [])
        ranked_doc_ids = []
        for doc_id, score in results:
            ranked_doc_ids.append(doc_id)
        total_ap = total_ap + average_precision(ranked_doc_ids, relevant_doc_ids)
        total_ndcg = total_ndcg + ndcg_at_10(ranked_doc_ids, relevant_doc_ids)
    num_queries = len(qrels)
    return {"map": total_ap / num_queries, "ndcg@10": total_ndcg / num_queries}
