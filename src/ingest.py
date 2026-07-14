"""
Ingest incidents.json into:
  1. A persistent Chroma collection (dense retrieval)
  2. A pickled BM25 index (sparse retrieval)

Run once after generate_data.py, and again any time the corpus changes.

Usage:
    python src/ingest.py --in data/incidents.json
"""
import argparse
import json
import os
import pickle
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi

load_dotenv()
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "text-embedding-3-small")

CHROMA_DIR = "data/chroma_db"
BM25_PATH = "data/bm25_index.pkl"
COLLECTION_NAME = "incidents"


def report_to_document(report: dict) -> str:
    """Flatten a structured incident report into the text blob we embed/search."""
    return (
        f"Equipment: {report['equipment_class']} | Component: {report['component']} | "
        f"Failure mode: {report['failure_mode']} | Severity: {report['severity']}\n"
        f"Symptoms: {report['symptom_narrative']}\n"
        f"Root cause: {report['root_cause_narrative']}\n"
        f"Resolution: {report['resolution_narrative']}"
    )


def tokenize(text: str) -> list:
    return text.lower().replace("/", " ").replace(",", " ").replace(".", " ").split()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="in_path", type=str, default="data/incidents.json")
    args = parser.parse_args()

    reports = json.loads(Path(args.in_path).read_text())
    print(f"Loaded {len(reports)} incident reports")

    # ---- Dense index (Chroma, embedded/local, no server needed) ----
    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    openai_ef = embedding_functions.OpenAIEmbeddingFunction(
        api_key=os.environ["OPENAI_API_KEY"], model_name=EMBEDDING_MODEL
    )
    # Fresh collection each run so re-ingesting doesn't duplicate/stale-out.
    try:
        chroma_client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = chroma_client.create_collection(name=COLLECTION_NAME, embedding_function=openai_ef)

    documents = [report_to_document(r) for r in reports]
    ids = [r["id"] for r in reports]
    metadatas = [
        {
            "equipment_class": r["equipment_class"],
            "component": r["component"],
            "failure_mode": r["failure_mode"],
            "severity": r["severity"],
            "downtime_hours": r.get("downtime_hours", 0),
        }
        for r in reports
    ]

    # Chroma batches internally, but keep batches modest for API rate limits.
    BATCH = 100
    for i in range(0, len(documents), BATCH):
        collection.add(
            documents=documents[i : i + BATCH],
            ids=ids[i : i + BATCH],
            metadatas=metadatas[i : i + BATCH],
        )
    print(f"Indexed {len(documents)} documents into Chroma collection '{COLLECTION_NAME}'")

    # ---- Sparse index (BM25, pure python) ----
    tokenized = [tokenize(d) for d in documents]
    bm25 = BM25Okapi(tokenized)
    with open(BM25_PATH, "wb") as f:
        pickle.dump({"bm25": bm25, "ids": ids, "documents": documents, "reports": reports}, f)
    print(f"Wrote BM25 index to {BM25_PATH}")


if __name__ == "__main__":
    main()
