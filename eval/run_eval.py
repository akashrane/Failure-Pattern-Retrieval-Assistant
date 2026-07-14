"""
Two evaluations:

1. precision_at_k -- the metric that actually matters for this project:
   of the top-k retrieved cases, what fraction share the TRUE labeled
   failure_mode of the query (using eval/labeled_queries.json)? This is
   a stronger signal than generic embedding-similarity metrics because it
   directly measures whether retrieval finds root-cause-similar cases,
   not just wording-similar ones.

2. RAGAS -- faithfulness / answer relevancy on the generated briefings,
   to catch hallucination (claims not backed by retrieved cases).

Usage:
    python eval/run_eval.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from retrieval import hybrid_retrieve, get_reports_by_ids


def precision_at_k(labeled_path: str = "eval/labeled_queries.json", k: int = 5) -> float:
    items = json.loads(Path(labeled_path).read_text())
    items = [i for i in items if not i.get("_comment")]  # drop template comment row
    if not items:
        print("No labeled queries yet -- fill in eval/labeled_queries.json first.")
        return 0.0

    hits = 0
    total = 0
    for item in items:
        matches = hybrid_retrieve(item["query"], top_n=k)
        ids = [doc_id for doc_id, _ in matches]
        reports = get_reports_by_ids(ids)
        retrieved_modes = [r["failure_mode"] for r in reports]
        correct = sum(1 for m in retrieved_modes if m == item["expected_failure_mode"])
        hits += correct
        total += len(retrieved_modes)
        print(f"query: {item['query'][:60]}... -> {correct}/{len(retrieved_modes)} correct failure_mode matches")

    precision = hits / total if total else 0.0
    print(f"\nOverall precision@{k}: {precision:.2f}")
    return precision


if __name__ == "__main__":
    precision_at_k()
    print(
        "\nFor RAGAS faithfulness/answer-relevancy on generated briefings, build a small "
        "dataset of {question, contexts, answer} triples from generate_briefing.py outputs "
        "and run ragas.evaluate() -- left as a follow-on step once you have real generation "
        "outputs to evaluate (see README, Week 4)."
    )
