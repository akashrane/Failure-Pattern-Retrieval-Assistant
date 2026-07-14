"""
Hybrid retrieval: dense (Chroma) + sparse (BM25) fused with Reciprocal Rank
Fusion, optional metadata pre-filtering, then cross-encoder reranking.

This module has no CLI -- it's imported by app.py and eval.py.
"""
import os
import pickle
from functools import lru_cache

import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from sentence_transformers import CrossEncoder

from ingest import CHROMA_DIR, BM25_PATH, COLLECTION_NAME, tokenize

load_dotenv()
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "text-embedding-3-small")
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=1)
def _get_chroma_collection():
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    openai_ef = embedding_functions.OpenAIEmbeddingFunction(
        api_key=os.environ["OPENAI_API_KEY"], model_name=EMBEDDING_MODEL
    )
    return client.get_collection(name=COLLECTION_NAME, embedding_function=openai_ef)


@lru_cache(maxsize=1)
def _get_bm25_index():
    with open(BM25_PATH, "rb") as f:
        return pickle.load(f)


@lru_cache(maxsize=1)
def _get_reranker():
    return CrossEncoder(RERANKER_MODEL)


def dense_search(query: str, k: int = 20, where: dict | None = None):
    collection = _get_chroma_collection()
    kwargs = {"query_texts": [query], "n_results": k}
    if where:
        kwargs["where"] = where
    res = collection.query(**kwargs)
    ids = res["ids"][0]
    docs = res["documents"][0]
    return list(zip(ids, docs))


def sparse_search(query: str, k: int = 20, equipment_class: str | None = None):
    idx = _get_bm25_index()
    scores = idx["bm25"].get_scores(tokenize(query))
    ranked = sorted(zip(idx["ids"], idx["documents"], idx["reports"], scores), key=lambda x: x[3], reverse=True)
    if equipment_class:
        ranked = [r for r in ranked if r[2]["equipment_class"] == equipment_class]
    return [(r[0], r[1]) for r in ranked[:k]]


def reciprocal_rank_fusion(result_lists: list[list[tuple]], k: int = 60) -> list[tuple]:
    """Standard RRF: score = sum(1 / (k + rank)) across each ranked list."""
    scores: dict[str, float] = {}
    docs: dict[str, str] = {}
    for results in result_lists:
        for rank, (doc_id, doc_text) in enumerate(results):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
            docs[doc_id] = doc_text
    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [(doc_id, docs[doc_id]) for doc_id, _ in fused]


def rerank(query: str, candidates: list[tuple], top_n: int = 6) -> list[tuple]:
    if not candidates:
        return []
    reranker = _get_reranker()
    pairs = [[query, doc_text] for _, doc_text in candidates]
    scores = reranker.predict(pairs)
    scored = list(zip(candidates, scores))
    scored.sort(key=lambda x: x[1], reverse=True)
    return [c for c, _ in scored[:top_n]]


def hybrid_retrieve(query: str, equipment_class: str | None = None, top_n: int = 6) -> list[tuple]:
    """Full pipeline: dense + sparse -> RRF fusion -> cross-encoder rerank."""
    where = {"equipment_class": equipment_class} if equipment_class else None
    dense = dense_search(query, k=20, where=where)
    sparse = sparse_search(query, k=20, equipment_class=equipment_class)
    fused = reciprocal_rank_fusion([dense, sparse])
    return rerank(query, fused[:30], top_n=top_n)


def get_reports_by_ids(ids: list[str]) -> list[dict]:
    idx = _get_bm25_index()
    lookup = {r["id"]: r for r in idx["reports"]}
    return [lookup[i] for i in ids if i in lookup]
