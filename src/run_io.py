"""Read and write ranked results in TREC run format. See README.md."""

import os


def write_run(run, path, run_name):
    """
    Write {query_id: [(doc_id, score), ...]} to a TREC run file.
    Each line: query_id Q0 doc_id rank score run_name. Lists must already be sorted, best first.
    """
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w") as f:
        for query_id, results in run.items():
            for rank, (doc_id, score) in enumerate(results, start=1):
                f.write("%s Q0 %s %d %.6f %s\n" % (query_id, doc_id, rank, score, run_name))


def read_run(path):
    """Read a TREC run file into {query_id: [(doc_id, score), ...]}, sorted by score, best first."""
    run = {}
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) != 6:
                continue
            query_id, _, doc_id, _, score, _ = parts
            if query_id not in run:
                run[query_id] = []
            run[query_id].append((doc_id, float(score)))

    # re-sort in case the file wasn't in order
    for query_id in run:
        run[query_id].sort(key=lambda pair: (-pair[1], pair[0]))
    return run
