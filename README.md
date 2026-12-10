# Finance Q&A Retrieval Engine (CS410)
 
A search engine over community answers to personal finance questions, using the FiQA-2018 dataset. We compare three ranking methods from class: BM25, query likelihood with Dirichlet smoothing (QL), and BM25 with RM3 query expansion. Everything is evaluated with MAP and nDCG@10.

**Demo video:** [Watch on Illinois MediaSpace](https://mediaspace.illinois.edu/media/t/1_z35mxwyv)

## Files
 
- `app.py` - Streamlit UI (uses the tuned settings for all three rankers)
- `requirements.txt` - Python dependencies
- `src/data.py` - loads FiQA docs, queries, and qrels through `ir_datasets`
- `src/preprocess.py` - the shared `tokenize()` used for docs and queries
- `src/index.py` - builds, pickles, and loads the inverted index (`data/index.pkl`)
- `src/bm25.py` - BM25 (`search` and `search_weighted`)
- `src/ql_dirichlet.py` - query likelihood with Dirichlet smoothing
- `src/rm3.py` - BM25 + RM3 pseudo-relevance feedback
- `src/evaluate.py` - MAP and nDCG@10
- `src/run_io.py` - reads/writes TREC-format run files
- `scripts/run_bm25.py`, `run_ql.py`, `run_rm3.py` - run a ranker on dev or test and save a run file in `runs/`
- `scripts/tune_bm25.py`, `tune_ql.py`, `tune_rm3.py` - grid searches on dev only (CSVs saved in `runs/`)
- `scripts/run_eval.py` - scores run files and prints a comparison table
- `scripts/search.py` - command-line search
 
## Why we didn't use Pyserini
 
Pyserini already has BM25, QL, and RM3, but we wrote everything ourselves. The main reasons:
 
- Pyserini needs Java 21 and about 2 GB of dependencies (including PyTorch). Ours only needs `ir_datasets`, `streamlit`, and plain Python, so it's much easier to set up.
- We wanted control over the tokenizer, index, and scoring. RM3 needed BM25 to take weighted query terms, so we added `search_weighted`, which was only a few lines.
- We wanted to actually understand how BM25, QL, and RM3 work, and compare them on the same index and preprocessing.
 
As a sanity check, our BM25 with default parameters gets test nDCG@10 = 0.229. The published BEIR baseline (Lucene BM25) is 0.236, so we're close.
 
## Setup
 
Run everything from the repo root so imports like `from src.data import ...` work. Python 3.9+ is fine.
 
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.index
```
 
The last command downloads FiQA-2018 (~17 MB) into `~/.ir_datasets/` the first time and builds `data/index.pkl` (~31 MB, gitignored) in about 5 seconds. Do this once before running anything else.
 
## Data
 
We use the BEIR version of FiQA through `ir_datasets`. Check that loading works with `python -m src.data`.
 
| | fields | size |
|---|---|---|
| docs (answers) | `doc_id`, `text` | 57,638 (no title field) |
| queries | `query_id`, `text` | dev: 500, test: 648 |
| qrels | `query_id`, `doc_id`, `relevance` | dev: 1,238, test: 1,706 |
 
- Relevance is always 1, so judgments are binary. Anything not in the qrels counts as non-relevant.
- Every dev and test query has at least one relevant doc.
- IDs are strings (like `'31'`), not ints. Keep them as strings everywhere.
- We use **dev** for tuning (k1, b, mu, RM3 settings) and **test** only for the final numbers. There's also a train split, but nothing we do is learned, so we skip it.
 
```python
from src.data import load_docs, load_queries, load_qrels
 
docs = load_docs()              # doc_id -> text
queries = load_queries("dev")   # query_id -> question text
qrels = load_qrels("dev")       # query_id -> {doc_id: relevance}
```
 
`load_qrels` only lists relevant docs, so check relevance with `doc_id in qrels[query_id]`.
 
## Preprocessing (`src/preprocess.py`)
 
```python
from src.preprocess import tokenize
tokenize("Should I pay off student loans or invest?")   # ['pay', 'student', 'loans', 'invest']
```
 
Docs and queries both go through `tokenize()`, otherwise query terms wouldn't match the index.
 
1. Lowercase.
2. Split on anything that isn't a letter or digit. We keep digits since numbers matter in finance ("401k", "529"). The downside is that "401(k)" becomes `401` and `k`, and "$1,000" becomes `1` and `000`. Queries are split the same way, so they still match.
3. Remove stopwords, using the standard English list (same as NLTK's). We copied it into the file so nothing extra needs installing. This also removes leftovers like `s` and `t` from "company's" and "don't".
4. No stemming. This was a team decision, so "loan" and "loans" are separate terms. We kept stemming off for all runs.
 
After tokenizing, the collection has 4,088,297 tokens, an average doc length of 70.9 tokens, and a vocabulary of 75,199 terms. 40 docs are empty (38 have empty text in the dataset and 2 are all stopwords). They stay in the index with length 0 and never show up in results. Tokenizing everything takes about 2 s.
 
## Inverted index (`src/index.py`)
 
Build it once (see Setup), then load it with:
 
```python
from src.index import load_index
index = load_index()   # about 1 s
```
 
It returns a plain dict with these keys:
 
- `postings`: `{term: [(doc_id, tf), ...]}`
- `df`: number of docs containing each term
- `cf`: total count of each term across the collection
- `doc_lengths`: `{doc_id: length in tokens}`
- `avg_doc_length` (70.9), `num_docs` (57,638), `total_tokens` (4,088,297)
 
If a term isn't in `postings`, it isn't in any doc, so check that before looking it up. For QL, `p(w|C) = index["cf"][w] / index["total_tokens"]`. Postings are in dataset order, not sorted by doc_id, but our term-at-a-time scoring doesn't need them sorted.
 
## BM25 (`src/bm25.py`)
 
```python
from src.bm25 import search, search_weighted
search("should I pay off student loans or invest?", k=10)        # [(doc_id, score), ...] best first
search_weighted({"student": 1.0, "loans": 1.0, "invest": 0.5}, k=10)  # weighted query, used by RM3
```
 
- Standard Okapi BM25 with `k1=1.2` and `b=0.75` by default. Both can be passed in for tuning.
- IDF is `log(1 + (N - df + 0.5) / (df + 0.5))`, the Lucene version. The `1 +` keeps it from going negative for very common terms, and it makes our scores closer to Pyserini's.
- Scoring is term-at-a-time, so only docs that contain a query term get scored.
- `search_weighted` expects terms that are already tokenized. `search(query)` tokenizes and uses each term's count as its weight, so the two give identical results when all weights are 1 (we tested this).
- Ties are broken by doc_id so runs are repeatable. The index loads on the first search and gets reused.
 
To run a whole split and write a run file (500 dev queries take about 6 s):
 
```
python -m scripts.run_bm25 --split dev                       # -> runs/bm25_dev.txt
python -m scripts.run_bm25 --split dev --k1 0.9 --b 0.45     # try other parameters
```
 
With default parameters we got dev nDCG@10 = 0.232 and test nDCG@10 = 0.229.
 
### Tuning BM25 (`scripts/tune_bm25.py`)
 
```
python -m scripts.tune_bm25                  # best setting by nDCG@10
python -m scripts.tune_bm25 --metric map     # or by MAP
```
 
This searches k1 in {0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1} and b in {0.3, 0.45, 0.6, 0.75, 0.9} (35 settings, about 3.5 min) on dev only. The split is hardcoded so we can't tune on test by accident. All settings go to `runs/tune_bm25_dev.csv`, and the script prints the best one plus the command for the final test run.
 
On dev, the best setting is k1=0.6, b=0.45 with nDCG@10 = 0.2412, versus 0.232 for the defaults. The top settings are basically a plateau (k1 0.6 to 0.9, b 0.3 to 0.6, all within 0.001), so the exact choice doesn't matter much. FiQA prefers a lower k1 (repeated terms count for less) and a lower b (less penalty for long answers) than the textbook defaults.
 
## QL-Dirichlet (`src/ql_dirichlet.py`)
 
```python
from src.ql_dirichlet import search
search("should I pay off student loans or invest?", k=10, mu=250)   # [(doc_id, score), ...] best first
```
 
This scores each doc by the log-likelihood of the query under a Dirichlet-smoothed language model of that doc. We use a rearranged form of the formula so we only loop over the docs in the query terms' postings lists instead of the whole collection:
 
```
score(Q, D) = sum_{w in Q and D} c(w, Q) * log(1 + tf(w, D) / (mu * p(w|C)))
              + |Q| * log(mu / (|D| + mu))
              + sum_{w in Q} c(w, Q) * log(p(w|C))
```
 
`p(w|C)` comes from the index (see above). Query words that aren't in the index are skipped since their collection count is zero. `mu` controls how much we smooth toward the collection model (default `1500.0`), and ties are broken by `doc_id`.
 
```
python -m scripts.tune_ql                          # mu in [100, 250, 500, 750, 1000, 1500, 2000, 2500, 3000, 4000, 5000] -> runs/tune_ql_dev.csv
python -m scripts.tune_ql --metric map             # or best by MAP
python -m scripts.run_ql --split dev --mu 250      # -> runs/ql_dev.txt
```
 
The best `mu` on dev is 250 (nDCG@10 = 0.2383, MAP = 0.1978), much lower than the usual 1500 to 2000. We think it's because FiQA answers are short (70.9 tokens on average), so a big `mu` lets the collection model drown out the terms that actually match. We didn't test that directly.
 
## BM25 + RM3 (`src/rm3.py`)
 
```python
from src.rm3 import search
search("should I pay off student loans or invest?", k=10, fb_docs=10, fb_terms=20, orig_weight=0.7, k1=0.6, b=0.45)
```
 
RM3 expands the query using feedback from a first BM25 pass:
 
1. Tokenize the query and build `P(w|Q) = c(w, Q) / |Q|`.
2. Run `bm25.search()` and take the top `fb_docs` docs as feedback.
3. Build RM1 from those docs. The BM25 scores are normalized to sum to 1 (`score / sum(scores)`), and each term gets `doc_weight * (tf / doc_len)` added for every feedback doc.
4. Keep the top `fb_terms` terms, re-normalize their weights to sum to 1, and mix with the original query: `weight(w) = orig_weight * P(w|Q) + (1 - orig_weight) * P_RM1(w)`.
5. Pass the `{term: weight}` dict to `bm25.search_weighted()` for the final ranking.
 
Parameters (defaults in parentheses): `fb_docs` (10), `fb_terms` (15), `orig_weight` (0.5), and `k1` (1.2) and `b` (0.75), which go to both BM25 passes.
 
```
python -m scripts.tune_rm3 --k1 0.6 --b 0.45       # 36 settings (fb_docs in [5,10,20], fb_terms in [10,15,20], orig_weight in [0.4,0.5,0.6,0.7]) -> runs/tune_rm3_dev.csv
python -m scripts.run_rm3 --split dev --fb-docs 10 --fb-terms 20 --orig-weight 0.7 --k1 0.6 --b 0.45
```
 
The best dev setting was `fb_docs=10, fb_terms=20, orig_weight=0.7`, with dev nDCG@10 = 0.2356 versus 0.2412 for plain BM25. So RM3 didn't help here.
 
Our guess is query drift. FiQA answers are short, casual, and full of personal opinions, so the top feedback docs probably pull in off-topic words that hurt the second pass. It fits that tuning picked the highest `orig_weight` in the grid (0.7), which leans on the expansion as little as it could. We haven't looked at the actual expansion terms, so this is a guess.
 
## Run files (`src/run_io.py`)
 
```python
from src.run_io import write_run, read_run
write_run(run, "runs/bm25_dev.txt", "bm25")   # run = {query_id: [(doc_id, score), ...]} best first
run = read_run("runs/bm25_dev.txt")           # same dict back, sorted best first
```
 
On disk it's TREC run format, one line per result: `query_id Q0 doc_id rank score run_name`. The `runs/` folder is gitignored.
 
## Evaluation (`src/evaluate.py`, `scripts/run_eval.py`)
 
```python
from src.evaluate import evaluate_run
evaluate_run(run, qrels)   # {"map": ..., "ndcg@10": ...}
```
 
- `run` is what `read_run` returns and `qrels` is what `load_qrels` returns.
- Relevance is binary, so every relevant doc has gain 1 in nDCG@10.
- AP divides by the number of relevant docs for the query, so relevant docs we never retrieved pull it down.
- The averages are over every query in the qrels, not just the ones in the run. A query with no results (say, all its words are stopwords) gets 0 instead of being skipped, which would inflate the scores.
 
Make the run files first, then compare:
 
```
python -m scripts.run_eval --split dev                    # reads runs/bm25_dev.txt, runs/ql_dev.txt, runs/rm3_dev.txt
python -m scripts.run_eval --split dev --runs runs/a.txt runs/b.txt   # or any run files
```
 
This prints one row per run file and one column per metric, and skips missing files with a message. Only use `--split test` for the final numbers.
 
## Final results
 
Each method uses its best dev settings, and we ran test once after tuning.
 
| method | settings | test MAP | test nDCG@10 | dev MAP | dev nDCG@10 |
|---|---|---|---|---|---|
| **BM25** | k1=0.6, b=0.45 | **0.1933** | **0.2378** | 0.2004 | 0.2412 |
| QL-Dirichlet | mu=250 | 0.1856 | 0.2294 | 0.1978 | 0.2383 |
| BM25 + RM3 | fb_docs=10, fb_terms=20, orig_weight=0.7, BM25 k1=0.6, b=0.45 | 0.1772 | 0.2272 | 0.1973 | 0.2356 |
 
Test has 648 queries and dev has 500. MAP is over the top 100 results per query.
 
- BM25 is best on both splits, and the order (BM25 > QL > RM3) is the same on dev and test.
- Tuned BM25 slightly beats the published BEIR baseline for FiQA (0.236). With default settings it scored 0.229.
- The gaps are small (about 0.01 nDCG@10 between BM25 and RM3 on test), so we wouldn't read too much into the exact order of QL and RM3.
 
To reproduce:
 
```
python -m scripts.run_bm25 --split test --k1 0.6 --b 0.45
python -m scripts.run_ql   --split test --mu 250
python -m scripts.run_rm3  --split test --fb-docs 10 --fb-terms 20 --orig-weight 0.7 --k1 0.6 --b 0.45
python -m scripts.run_eval --split test
```
 
## CLI search (`scripts/search.py`)
 
To try queries without opening Streamlit:
 
```
python -m scripts.search                      # BM25, top 5
python -m scripts.search --ranker ql --k 10   # QL-Dirichlet, top 10
python -m scripts.search --ranker rm3 --k 5   # BM25 + RM3, top 5
```
 
`--ranker` is `bm25` (default), `ql`, or `rm3`, and `--k` is how many results to print (default 5). It keeps asking for questions until you press Enter on an empty line, and prints the rank, doc_id, score, and the first 300 characters of each answer. It uses each ranker's default parameters, so use `app.py` for the tuned settings.
 
## Search UI (`app.py`)
 
```
python -m src.index      # once, if data/index.pkl doesn't exist yet
streamlit run app.py     # opens http://localhost:8501
```
 
Type a question, pick BM25, QL-Dirichlet, or BM25 + RM3, and you get the top 10 answers with scores. Long answers show a preview, and the full text is under "full answer".
 
Each method uses its best dev settings: BM25 k1=0.6, b=0.45; QL mu=250; RM3 fb_docs=10, fb_terms=20, orig_weight=0.7 on top of the tuned BM25. They're defined at the top of `app.py` if you want to adjust them. The first search with each method also loads the index, so it takes a few seconds, and later searches are fast.
 
## Team contributions
 
| member | work |
|---|---|
| Eldiar | repo setup, `src/data.py`, `src/preprocess.py`, `src/index.py`, `src/bm25.py`, `src/run_io.py`, `scripts/run_bm25.py`, `scripts/tune_bm25.py`, README |
| Olamide | `src/ql_dirichlet.py`, `src/rm3.py`, `scripts/run_ql.py`, `scripts/run_rm3.py`, `scripts/tune_ql.py`, `scripts/tune_rm3.py`, QL and RM3 docs |
| Anjay | `src/evaluate.py`, `scripts/search.py`, CLI docs |
| Hamza | `scripts/run_eval.py`, `app.py` |

## AI Disclosure
We used Claude Code as a development assistant for debugging and developing code. All architectural decisions, core logic, and final code reviews were completed by our team. 
