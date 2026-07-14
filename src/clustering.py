"""
Lightweight pattern-clustering layer.

Given the top-k retrieved historical incidents for a new anomaly, decide
whether they point to a single, well-supported failure-mode hypothesis
(a "systemic" signal worth flagging) or are a scattered mix (weak/no
consensus). This is deliberately simple -- majority-vote over the
failure_mode metadata field plus a confidence score -- because the point
is to demonstrate the *pattern*, not to over-engineer clustering for a
few hundred synthetic documents. A real fleet-scale version would use
embedding-space clustering (e.g. HDBSCAN over incident embeddings).
"""
from collections import Counter


def analyze_pattern(retrieved_reports: list[dict]) -> dict:
    if not retrieved_reports:
        return {"consensus_failure_mode": None, "confidence": 0.0, "support": 0, "total": 0}

    modes = [r["failure_mode"] for r in retrieved_reports]
    counts = Counter(modes)
    top_mode, top_count = counts.most_common(1)[0]
    confidence = top_count / len(retrieved_reports)

    return {
        "consensus_failure_mode": top_mode,
        "confidence": round(confidence, 2),
        "support": top_count,
        "total": len(retrieved_reports),
        "is_systemic_signal": confidence >= 0.5 and len(retrieved_reports) >= 3,
        "distribution": dict(counts),
    }
