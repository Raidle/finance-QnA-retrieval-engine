"""Search UI: ask a finance question, pick a ranking method, see the top answers. See README.md.

Run: streamlit run app.py
"""

import streamlit as st

from src import bm25, ql_dirichlet, rm3
from src.data import load_docs

def search_bm25(query, k):
    """BM25 with the tuned k1 and b."""
    return bm25.search(query, k=k, k1=0.6, b=0.45)


def search_ql(query, k):
    """QL-Dirichlet with the tuned mu."""
    return ql_dirichlet.search(query, k=k, mu=250)


def search_rm3(query, k):
    """BM25 + RM3 with the tuned feedback settings, on top of tuned BM25."""
    return rm3.search(query, k=k, fb_docs=10, fb_terms=20, orig_weight=0.7, k1=0.6, b=0.45)


METHODS = {
    "BM25": search_bm25,
    "QL-Dirichlet": search_ql,
    "BM25 + RM3": search_rm3,
}
NUM_RESULTS = 10
PREVIEW_CHARS = 400


@st.cache_resource
def get_docs():
    """Load the answer texts once and reuse them across searches."""
    return load_docs()


def show_result(rank, doc_id, score, text):
    """Show one answer: a short preview, with the full text in an expander if it's long."""
    st.markdown("**#%d** · doc %s · score %.3f" % (rank, doc_id, score))
    if len(text) <= PREVIEW_CHARS:
        st.text(text)
    else:
        st.text(text[:PREVIEW_CHARS] + "...")
        with st.expander("full answer"):
            st.text(text)
    st.divider()


st.title("Finance Q&A search")
st.caption("Community answers from FiQA-2018, ranked by the method you pick.")

query = st.text_input("Ask a personal-finance question", placeholder="should I pay off student loans or invest?")
method = st.selectbox("Ranking method", list(METHODS.keys()))

if query.strip() != "":
    docs = get_docs()
    # the first search for each method also loads the index, so it takes a few seconds
    with st.spinner("Searching..."):
        results = METHODS[method](query, k=NUM_RESULTS)

    if len(results) == 0:
        st.info("No matching answers. Try different words (very common words like 'the' are ignored).")
    rank = 1
    for doc_id, score in results:
        show_result(rank, doc_id, score, docs[doc_id])
        rank = rank + 1
